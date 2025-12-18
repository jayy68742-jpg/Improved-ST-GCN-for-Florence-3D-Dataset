import os
import numpy as np
import torch
import torch.optim as optim
import torch.utils.data as data

from model import *
from metric import accuracy
from config import get_args
from dataset import FlorenceDataset
#===========新添加的库=========
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
args = get_args()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# #加载之前预处理好地.pt或。pkl文件
# train_tensor, train_label = torch.load(args.train_path)
# #。。。（加载验证集和测试集）
# valid_tensor, valid_label = torch.load(args.valid_path)
# test_tensor , test_label  = torch.load(args.test_path)
#
# #放入DataLoader
# #这里的核心是，把全部数据打包成为一个个小批次（Batch）
# #这里的写法有问题，TensorDataset只是放了train_tensor（数据），没有放train_label，后面的取标签的方法很奇怪。
# train_loader = data.DataLoader(data.TensorDataset(train_tensor.to(device)),
# 							   batch_size = args.batch_size, shuffle=False)
# valid_loader = data.DataLoader(data.TensorDataset(valid_tensor.to(device)),
# 							   batch_size = args.batch_size, shuffle=False)
# test_loader  = data.DataLoader(data.TensorDataset(test_tensor.to(device)),
# 							   batch_size = args.batch_size, shuffle=False)
# train_label = train_label.to(device)
# valid_label = valid_label.to(device)
# test_label  = test_label.to(device)
train_set = FlorenceDataset(args.train_path,augment=False)
valid_set = FlorenceDataset(args.valid_path,augment=False)
test_set = FlorenceDataset(args.test_path,augment=False)

train_loader = data.DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
valid_loader = data.DataLoader(valid_set, batch_size=args.batch_size, shuffle=True)
test_loader = data.DataLoader(test_set, batch_size=args.batch_size, shuffle=True)


#gcn的核心部分，是一个15x15的矩阵，Florence的数据集的人体骨架有15个关节点
#在简单的gcn之中，骨架的结构是固定的，所以直接在代码之中写死
A = [[0,1,0,0,0,0,0,0,0,0,0,0,0,0,0],
	 [1,0,1,0,0,0,0,0,0,0,0,0,0,0,0],
	 [0,1,0,1,0,0,1,0,0,1,0,0,0,0,0],
	 [0,0,1,0,1,0,0,0,0,0,0,0,0,0,0],
	 [0,0,0,1,0,1,0,0,0,0,0,0,0,0,0],
	 [0,0,0,0,1,0,0,0,0,0,0,0,0,0,0],
	 [0,0,1,0,0,0,0,1,0,0,0,0,0,0,0],
	 [0,0,0,0,0,0,1,0,1,0,0,0,0,0,0],
	 [0,0,0,0,0,0,0,1,0,0,0,0,0,0,0],
	 [0,0,1,0,0,0,0,0,0,0,1,0,1,0,0],
	 [0,0,0,0,0,0,0,0,0,1,0,1,0,0,0],
	 [0,0,0,0,0,0,0,0,0,0,1,0,0,0,0],
	 [0,0,0,0,0,0,0,0,0,1,0,0,1,0,0],
	 [0,0,0,0,0,0,0,0,0,0,0,1,0,1,0],
	 [0,0,0,0,0,0,0,0,0,0,0,0,1,0,0]]
A = torch.from_numpy(np.asarray(A)).to(device)



#把刚才定义的矩阵A传给模型，模型就知道骨架长什么样了
input_dim = train_set.data.size(3)

model = GGCN(A, input_dim, args.num_classes,
			 [input_dim, input_dim*3], [input_dim*3, 16, 32, 64],
			 args.feat_dims, args.dropout_rate)
if device == 'cuda':
	model.cuda()

num_params = 0
for p in model.parameters():
	num_params += p.numel()
print(model)
print('The number of parameters: {}'.format(num_params))

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr = args.learning_rate, 
					   betas=[args.beta1, args.beta2], weight_decay = args.weight_decay)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=40, gamma = 0.1)

best_epoch = 0
best_acc = 0


# def train():
#     global best_epoch, best_acc
#
#     if args.start_epoch:
#         model.load_state_dict(torch.load(os.path.join(args.model_path,
#                                                       'model-%d.pkl' % (args.start_epoch))))
#
#     # Training
#     for epoch in range(args.start_epoch, args.num_epochs):
#         train_loss = 0
#         train_acc = 0
#
#         # 1. 修正：训练模式
#         model.train()
#
#         for i, x in enumerate(train_loader):
#             #1.前向传播（forward）
#             logit = model(x[0].float()) #把数据灌入模型，得到预测值logit
#             #2.获取标签！！！这里面就是坑
#             target = train_label[i]
#
#             #3.计算损失
#             loss = criterion(logit, target.view(1).long())
#
#
#             #反向传播三板斧
#             model.zero_grad()
#             loss.backward()
#             optimizer.step()
#
#             train_loss += loss.item()
#             train_acc += accuracy(logit, target.view(1))
#
#         # 2. 修正：Scheduler 应该放在 optimizer.step 之后（消除那个 Warning）
#         scheduler.step()
#
#         # 3. 核心修复：把 /i 改成 /len(train_loader)
#         print('[epoch', epoch + 1, '] Train loss:', train_loss / len(train_loader),
#               'Train Acc:', train_acc / len(train_loader))
#
#         #验证循环
#         #每隔十个epoch就停下来考一个期中考试
#         if (epoch + 1) % args.val_step == 0:
#             model.eval()
#             val_loss = 0
#             val_acc = 0
#             with torch.no_grad():
#                 for i, x in enumerate(valid_loader):
#                     logit = model(x[0].float())
#                     target = valid_label[i]
#
#                     val_loss += criterion(logit, target.view(1).long()).item()
#                     val_acc += accuracy(logit, target.view(1))
#
#                 # 4. 核心修复：把 /i 改成 /len(valid_loader)
#                 avg_val_acc = val_acc / len(valid_loader)
#                 avg_val_loss = val_loss / len(valid_loader)
#
#
#                 #如果当前验证集的准确率比历史最高还高，就保存模型参数到硬盘
#                 if best_acc <= avg_val_acc:
#                     best_epoch = epoch + 1
#                     best_acc = avg_val_acc
#                     torch.save(model.state_dict(), os.path.join(args.model_path, 'model-%d.pkl' % (best_epoch)))
#
#             print('Val loss:', avg_val_loss, 'Val Acc:', avg_val_acc)


def train():
    global best_epoch, best_acc

    if args.start_epoch:
        model.load_state_dict(torch.load(os.path.join(args.model_path,
                                                      'model-%d.pkl' % (args.start_epoch))))

    # ================= 1. 准备“日记本” =================
    # 用来记录每个 epoch 的数据
    train_losses = []
    train_accs = []
    val_losses = []
    val_accs = []
    val_epochs = []  # 记录验证集是在第几个 epoch 测的
    # ==================================================

    # Training
    for epoch in range(args.start_epoch, args.num_epochs):
        train_loss = 0
        train_acc = 0

        # 训练模式
        model.train()

        # for i, x in enumerate(train_loader):
        #     logit = model(x[0].float())
        #     target = train_label[i]
        for i,(data,label) in enumerate(train_loader):
            data = data.float().to(device)
            label = label.long().to(device)

            logit = model(data)

            loss = criterion(logit, label)

            #loss = criterion(logit, target.view(1).long())

            model.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item()
            train_acc += accuracy(logit, label)

        scheduler.step()

        # 计算本轮的平均值
        avg_train_loss = train_loss / len(train_loader)
        avg_train_acc = train_acc / len(train_loader)

        # ================= 2. 写入训练“日记” =================
        train_losses.append(avg_train_loss)
        train_accs.append(avg_train_acc)
        # ===================================================

        print('[epoch', epoch + 1, '] Train loss:', avg_train_loss,
              'Train Acc:', avg_train_acc)

        # 验证环节
        if (epoch + 1) % args.val_step == 0:
            model.eval()
            val_loss = 0
            val_acc = 0

            with torch.no_grad():
                for i, (data,label) in enumerate(valid_loader):
                    data = data.float().to(device)
                    label = label.long().to(device)

                    logit = model(data)

                    val_loss += criterion(logit, label).item()
                    val_acc += accuracy(logit, label)

                avg_val_acc = val_acc / len(valid_loader)
                avg_val_loss = val_loss / len(valid_loader)

                # ================= 3. 写入验证“日记” =================
                val_losses.append(avg_val_loss)
                val_accs.append(avg_val_acc)
                val_epochs.append(epoch + 1)  # 记录当前的 epoch 数
                # ===================================================

                if best_acc <= avg_val_acc:
                    best_epoch = epoch + 1
                    best_acc = avg_val_acc
                    torch.save(model.state_dict(), os.path.join(args.model_path, 'model-%d.pkl' % (best_epoch)))

            print('Val loss:', avg_val_loss, 'Val Acc:', avg_val_acc)

    # ================= 4. 训练结束，开始画图 =================
    print("训练结束，正在绘制 Loss 和 Accuracy 曲线...")

    # 创建一个画布，里面有 1 行 2 列两个图
    plt.figure(figsize=(15, 5))

    # --- 画左边的图：Loss ---
    plt.subplot(1, 2, 1)  # 1行2列的第1个
    # 画训练 Loss (蓝线)
    plt.plot(range(1, len(train_losses) + 1), train_losses, label='Train Loss', color='blue')
    # 画验证 Loss (红点线)，注意 x 轴要用 val_epochs
    if len(val_losses) > 0:
        plt.plot(val_epochs, val_losses, label='Valid Loss', color='red', linestyle='--')
    plt.title('Training & Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()  # 显示图例

    # --- 画右边的图：Accuracy ---
    plt.subplot(1, 2, 2)  # 1行2列的第2个
    # 画训练 Acc (蓝线)
    plt.plot(range(1, len(train_accs) + 1), train_accs, label='Train Acc', color='blue')
    # 画验证 Acc (红点线)
    if len(val_accs) > 0:
        plt.plot(val_epochs, val_accs, label='Valid Acc', color='red', linestyle='--')
    plt.title('Training & Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.tight_layout()  # 调整间距防止重叠
    plt.show()  # 弹窗显示
    # ========================================================


#测试函数，
# def test():
#     global best_epoch
#
#     # 加载最好的模型
#     model.load_state_dict(torch.load(os.path.join(args.model_path,
#                                                   'model-%d.pkl' % (best_epoch))))
#     print("load model from 'model-%d.pkl'" % (best_epoch))
#
#     model.eval()
#     test_loss = 0
#     test_acc = 0
#     with torch.no_grad():
#         for i, x in enumerate(test_loader):
#             logit = model(x[0].float())
#             target = test_label[i]
#
#             test_loss += criterion(logit, target.view(1).long()).item()
#             test_acc += accuracy(logit, target.view(1))
#
#     # 5. 核心修复：把 /i 改成 /len(test_loader)
#     print('Test loss:', test_loss / len(test_loader),
#           'Test Acc:', test_acc / len(test_loader))

def test():
    global best_epoch

    # 1. 加载最好的那个模型
    model_path = os.path.join(args.model_path, 'model-%d.pkl' % (best_epoch))
    print(f"Loading model from: {model_path}")
    model.load_state_dict(torch.load(model_path))

    model.eval()

    # === 新增：用来存放所有的“预测结果”和“正确答案” ===
    all_preds = []
    all_labels = []
    # ==============================================

    test_loss = 0
    test_acc = 0

    with torch.no_grad():
        for i, (data,label) in enumerate(test_loader):
            # 这里的 x[0] 是数据
            data = data.float().to(device)
            # 这里的 test_label[i] 是单个标签，我们需要把它处理一下
            # 注意：这里为了防止你的代码报错，我稍微兼容了一下你原本的写法
            # 但如果你运行报错，可能需要检查这里
            label = label.long().to(device)

            logit = model(data)  # 算出预测概率

            test_loss += criterion(logit, label).item()
            test_acc += accuracy(logit, label)

            # === 新增：收集数据 ===
            # logit 是概率，max(1)[1] 取出概率最大的那个类别的编号
            pred = torch.max(logit, 1)[1]

            # 把 GPU 上的数据转成普通数字，存进列表
            all_preds.append(pred.item())
            all_labels.append(label.item())
            # ====================

    print('Test loss:', test_loss / len(test_loader),
          'Test Acc:', test_acc / len(test_loader))

    # === 新增：画图逻辑 ===
    print("正在画图，请稍等...")

    # 1. 计算混淆矩阵 (Confusion Matrix)
    # 它会自动对比你的预测 (all_preds) 和答案 (all_labels)
    cm = confusion_matrix(all_labels, all_preds)

    # 2. 设置画图风格
    plt.figure(figsize=(10, 8))

    # 3. 画热力图
    # annot=True 表示在格子里写上数字
    # fmt='d' 表示数字是整数
    # cmap='Blues' 表示用蓝色深浅来表示数值大小
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')

    # 4. 加标签
    plt.xlabel('Predicted Label (Model Guessed)')
    plt.ylabel('True Label (Correct Answer)')
    plt.title('Confusion Matrix')

    # 5. 显示图片
    plt.show()  # 这会弹出一个窗口显示图片
    # ====================


if __name__ == '__main__':
	if args.mode == 'train':
		train()
	elif args.mode == 'test':
		best_epoch = args.test_epoch
	test()

