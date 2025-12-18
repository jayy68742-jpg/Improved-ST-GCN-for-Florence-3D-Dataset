import torch
import torch.nn as nn
import torch.nn.functional as F

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


import torch
import torch.nn as nn

# ================= 新增的代码 =================
class SELayer(nn.Module):
    # 修改点：把默认 reduction 改小一点，比如 2 或者 4
    def __init__(self, channel, reduction=4):
        super(SELayer, self).__init__()
        #1.压缩工具
        #他的作用是把一张很大的图压缩成一个点
        #无论是输入地时间和关节有多少，都压缩成为一个点
        self.avg_pool = nn.AdaptiveAvgPool2d(1)

        #2.计算中间层的通道数
        # 修改点：保证中间层至少有 1 个神经元，防止 9 // 16 = 0 的情况
        mid_channel = max(1, channel // reduction)


        #3.激励网络
        #这是一个由两个线性层组成的小神经网络
        self.fc = nn.Sequential(
            nn.Linear(channel, mid_channel, bias=False),#先降维
            nn.ReLU(inplace=True),                      #激活一下
            nn.Linear(mid_channel, channel, bias=False),#再变胖
            nn.Sigmoid()                                #把结果压缩成为0-1之间
        )

    def forward(self, x):#x的形状是【B，C，T，V】
        # 例如: [32, 64, 100, 15] (32个样本, 64个特征通道, 100帧, 15个关节)
        b, c, _, _ = x.size()
        # 1. 压缩 (Squeeze)
        # avg_pool 把后面 (100, 15) 这一大块求了平均值，变成了 (1, 1)
        # view(b, c) 把它拉平成一个向量。
        # y 的形状现在是 [32, 64] -> 每个样本有 64 个特征的“平均分”
        y = self.avg_pool(x).view(b, c)
        # 2. 激励 (Excitation)
        # 经过两层全连接层，算出权重。
        # view(b, c, 1, 1) 是为了把它变回四维，方便后面做乘法。
        # 此时 y 的形状是 [32, 64, 1, 1]，里面的值都是 0~1 之间的小数。
        y = self.fc(y).view(b, c, 1, 1)
        # 3. 加权 (Scale)
        # x 是原始数据 [32, 64, 100, 15]
        # y 是权重     [32, 64, 1,   1]
        # Python 会自动把 y 广播(expand)成同样大小，然后对应相乘。
        return x * y.expand_as(x)


class GraphConvolution(nn.Module):
    def __init__(self, input_dim, output_dim, num_vetex, act=F.relu, dropout=0.5, bias=True):
        super(GraphConvolution, self).__init__()

        self.alpha = 1.
        self.act = act
        self.dropout = nn.Dropout(dropout)

        # 注意：这里的 device 取决于你 main.py 里有没有定义 device
        # 如果报错说 device 未定义，可以把 .to(device) 去掉，PyTorch会自动处理
        self.weight = nn.Parameter(torch.randn(input_dim, output_dim)).to(device)
        if bias:
            self.bias = nn.Parameter(torch.randn(output_dim)).to(device)
        else:
            self.bias = None

        for w in [self.weight]:
            nn.init.xavier_normal_(w)

        # =========== 修改点 1: 初始化注意力模块 ===========
        # output_dim 就是输出的通道数
        self.se = SELayer(output_dim,reduction=2).to(device)
        # ===============================================

    def normalize(self, m):
        #在数学之上是一个归一化的操作
        rowsum = torch.sum(m, 0)
        r_inv = torch.pow(rowsum, -0.5)
        r_mat_inv = torch.diag(r_inv).float()
        m_norm = torch.mm(r_mat_inv, m)
        m_norm = torch.mm(m_norm, r_mat_inv)
        return m_norm

    def forward(self, adj, x):
        # x 的形状是 (N, T, V, Cin) -> 通道在最后
        x = self.dropout(x)

        # K-ordered Chebyshev polynomial (这一块保持原样)
        #1.准备邻接矩阵，这一步是为了看更远的邻居
        adj_norm = self.normalize(adj)
        #2.特征变换，矩阵点积
        sqr_norm = self.normalize(torch.mm(adj, adj))
        m_norm = self.alpha * adj_norm + (1. - self.alpha) * sqr_norm

        # 线性变换: (N,T,V,Cin) * (Cin,Cout) -> (N,T,V,Cout)
        x_tmp = torch.einsum('abcd,de->abce', x, self.weight)

        # 图卷积: (V,V) * (N,T,V,Cout) -> (N,T,V,Cout)
        x_out = torch.einsum('ij,abid->abjd', m_norm, x_tmp)

        if self.bias is not None:
            x_out += self.bias

        #[X,T,V,C_OUT]
        x_out = self.act(x_out)  # 激活函数

        # =========== 修改点 2: 插入注意力机制 ===========
        # 现在的 x_out 形状是 (N, T, V, C)
        # 但是 SELayer 需要 (N, C, T, V)

        # 1. 维度换位: 把 Channel 放到第2个位置 (index 1)
        x_se_input = x_out.permute(0, 3, 1, 2)

        # 2. 放入注意力模块计算
        #输出的结果是[N,C,T,V]
        x_se_output = self.se(x_se_input)

        # 3. 维度换回: 把 Channel 放回最后，变回 (N, T, V, C)
        x_out = x_se_output.permute(0, 2, 3, 1)
        # ===============================================

        return x_out
		

class StandConvolution(nn.Module):#标准卷积，直接使用CNN的方法
	def __init__(self, dims, num_classes, dropout):
		super(StandConvolution, self).__init__()

		self.dropout = nn.Dropout(dropout)
		self.conv = nn.Sequential(
								   nn.Conv2d(dims[0], dims[1], kernel_size=5, stride=2),
								   nn.InstanceNorm2d(dims[1]),
								   nn.ReLU(inplace=True),
								   #nn.AvgPool2d(3, stride=2),
								   nn.Conv2d(dims[1], dims[2], kernel_size=5, stride=2),
								   nn.InstanceNorm2d(dims[2]),
								   nn.ReLU(inplace=True),
								   #nn.AvgPool2d(3, stride=2),
								   nn.Conv2d(dims[2], dims[3], kernel_size=5, stride=2),
								   nn.InstanceNorm2d(dims[3]),
								   nn.ReLU(inplace=True),
								   #nn.AvgPool2d(3, stride=2)
								   ).to(device)

		self.fc = nn.Linear(dims[3]*3, num_classes).to(device)

	def forward(self, x):
		x = self.dropout(x.permute(0,3,1,2))
		x_tmp = self.conv(x)
		x_out = self.fc(x_tmp.view(x.size(0), -1))

		return x_out


class StandRecurrent(nn.Module):
	def __init__(self, dims, num_classes, dropout):
		super(StandRecurrent, self).__init__()
        #LSTM(长短期记忆网络)
        #他把某一时刻的所有节点特征拉成了一个条直线输入了进去
		self.lstm = nn.LSTM(dims[0]*45, dims[1], batch_first=True,
							dropout=0).to(device)
		self.fc = nn.Linear(dims[1], num_classes).to(device)

	def forward(self, x):
		x_tmp,_ = self.lstm(x.contiguous().view(x.size(0), x.size(1), -1))
		x_out = self.fc(x_tmp[:,-1])

		return x_out
