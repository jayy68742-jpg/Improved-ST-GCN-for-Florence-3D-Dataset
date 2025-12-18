import torch
import torch.nn as nn
import torch.nn.functional as F

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


import torch
import torch.nn as nn

# ================= 新增的代码 =================
# class SELayer(nn.Module):
#     # 修改点：把默认 reduction 改小一点，比如 2 或者 4
#     def __init__(self, channel, reduction=4):
#         super(SELayer, self).__init__()
#         self.avg_pool = nn.AdaptiveAvgPool2d(1)
#
#         # 修改点：保证中间层至少有 1 个神经元，防止 9 // 16 = 0 的情况
#         mid_channel = max(1, channel // reduction)
#
#         self.fc = nn.Sequential(
#             nn.Linear(channel, mid_channel, bias=False),
#             nn.ReLU(inplace=True),
#             nn.Linear(mid_channel, channel, bias=False),
#             nn.Sigmoid()
#         )
#
#     def forward(self, x):
#         b, c, _, _ = x.size()
#         y = self.avg_pool(x).view(b, c)
#         y = self.fc(y).view(b, c, 1, 1)
#         return x * y.expand_as(x)


# ================= 新的 Spatial Attention =================
# class SpatialAttention(nn.Module):
#     def __init__(self, kernel_size=7):
#         super(SpatialAttention, self).__init__()
#         assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
#         padding = 3 if kernel_size == 7 else 1
#
#         # 它可以同时关注 最大特征 和 平均特征
#         self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
#         self.sigmoid = nn.Sigmoid()
#
#     def forward(self, x):
#         # x: (N, C, T, V)
#         # 1. 在通道维度上做 平均池化 -> (N, 1, T, V)
#         avg_out = torch.mean(x, dim=1, keepdim=True)
#         # 2. 在通道维度上做 最大池化 -> (N, 1, T, V)
#         max_out, _ = torch.max(x, dim=1, keepdim=True)
#         # 3. 拼接 -> (N, 2, T, V)
#         x = torch.cat([avg_out, max_out], dim=1)
#         # 4. 卷积 + Sigmoid -> 得到空间权重图
#         x = self.conv1(x)
#         return self.sigmoid(x)
# # ========================================================


class h_sigmoid(nn.Module):
    def __init__(self, inplace=True):
        super(h_sigmoid, self).__init__()
        self.relu = nn.ReLU6(inplace=inplace)

    def forward(self, x):
        return self.relu(x + 3) / 6


class h_swish(nn.Module):
    def __init__(self, inplace=True):
        super(h_swish, self).__init__()
        self.sigmoid = h_sigmoid(inplace=inplace)

    def forward(self, x):
        return x * self.sigmoid(x)


class CoordAtt(nn.Module):
    def __init__(self, inp, reduction=32):
        super(CoordAtt, self).__init__()
        # 这里的 pool 会分别压缩 H(时间) 和 W(关节)
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        mip = max(8, inp // reduction)

        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = h_swish()

        self.conv_h = nn.Conv2d(mip, inp, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, inp, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        # x: (N, C, H, W) -> 这里对应 (N, C, T, V)
        identity = x

        n, c, h, w = x.size()
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)

        y = torch.cat([x_h, x_w], dim=2)
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)

        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)

        a_h = self.conv_h(x_h).sigmoid()
        a_w = self.conv_w(x_w).sigmoid()

        out = identity * a_h * a_w

        return out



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
        self.sa = CoordAtt(output_dim, reduction=4).to(device)
        # ===============================================

    def normalize(self, m):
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
        adj_norm = self.normalize(adj)
        sqr_norm = self.normalize(torch.mm(adj, adj))
        m_norm = self.alpha * adj_norm + (1. - self.alpha) * sqr_norm

        # 线性变换: (N,T,V,Cin) * (Cin,Cout) -> (N,T,V,Cout)
        x_tmp = torch.einsum('abcd,de->abce', x, self.weight)

        # 图卷积: (V,V) * (N,T,V,Cout) -> (N,T,V,Cout)
        x_out = torch.einsum('ij,abid->abjd', m_norm, x_tmp)

        if self.bias is not None:
            x_out += self.bias

        x_out = self.act(x_out)  # 激活函数

        # =========== 修改点 2: 插入注意力机制 ===========
        # 现在的 x_out 形状是 (N, T, V, C)
        # 但是 SELayer 需要 (N, C, T, V)

        # 1. 维度换位: 把 Channel 放到第2个位置 (index 1)
        x_ca_input = x_out.permute(0, 3, 1, 2)

        # 2. 放入注意力模块计算
        x_ca_output = self.sa(x_ca_input)

        # 3. 维度换回: 把 Channel 放回最后，变回 (N, T, V, C)
        x_out = x_ca_output.permute(0, 2, 3, 1)
        # ===============================================

        return x_out
		

class StandConvolution(nn.Module):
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

		self.lstm = nn.LSTM(dims[0]*45, dims[1], batch_first=True,
							dropout=0).to(device)
		self.fc = nn.Linear(dims[1], num_classes).to(device)

	def forward(self, x):
		x_tmp,_ = self.lstm(x.contiguous().view(x.size(0), x.size(1), -1))
		x_out = self.fc(x_tmp[:,-1])

		return x_out
