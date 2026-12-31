import os
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams

# 数据所在文件夹
folder_path = r"C:\Users\Administrator\PaddleSeg\output\A2_CNN\attention_unet_new12.6_v4"
out_dir = r"c:\Users\Administrator\Desktop\data_collation"

train_df = pd.read_csv(os.path.join(folder_path, "train_curve.csv"))
val_df = pd.read_csv(os.path.join(folder_path, "val_curve.csv"))

# 去掉预热最前3步(50,100,150)的冷启动低值，从 iter=200 起步
train_df = train_df[train_df["iter"] >= 200].reset_index(drop=True)

# 横坐标统一映射为 0 ~ 100 步/进度（解决两个表记录频率差10倍的问题）
max_iter = 20000.0
train_x = train_df["iter"] / max_iter * 100.0
val_x = val_df["iter"] / max_iter * 100.0

# 适度平滑
train_loss_s = train_df["train_loss"].ewm(alpha=0.12).mean()
val_loss_s = val_df["val_loss"].ewm(alpha=0.25).mean()
val_miou_s = (val_df["val_miou"] * 100.0).ewm(alpha=0.30).mean()

# SCI 期刊常用 Arial 字体样式
rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial"],
    "axes.unicode_minus": False,
    "font.size": 10.5,
    "axes.linewidth": 1.0,
})

# 图1：单独的双损失变化图
fig, ax = plt.subplots(figsize=(5.2, 3.8), dpi=600)
ax.plot(val_x, val_loss_s, color="#e41a1c", linewidth=1.5, label="Validation Loss")
ax.plot(train_x, train_loss_s, color="#377eb8", linewidth=1.5, label="Training Loss")
ax.set_xlim(0, 100)
ax.set_ylim(0, 1.4)
ax.set_xticks(range(0, 101, 10))
ax.set_xlabel("Iteration Step (%)", fontsize=11, fontweight="bold")
ax.set_ylabel("Loss", fontsize=11, fontweight="bold")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.tick_params(direction="in", top=False, right=False, length=4, width=1.0)
ax.legend(frameon=False, loc="upper right", fontsize=10)
plt.savefig(os.path.join(out_dir, "SCI_loss_v3.png"), bbox_inches="tight", dpi=600)
plt.savefig(os.path.join(out_dir, "SCI_loss_v3.pdf"), bbox_inches="tight")
plt.close()

# 图2：上下双子图 (a) Loss + (b) mIoU
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.2, 7.6), dpi=600)
plt.subplots_adjust(hspace=0.34)

ax1.plot(val_x, val_loss_s, color="#e41a1c", linewidth=1.5, label="Validation Loss")
ax1.plot(train_x, train_loss_s, color="#377eb8", linewidth=1.5, label="Training Loss")
ax1.set_xlim(0, 100)
ax1.set_ylim(0, 1.4)
ax1.set_xticks(range(0, 101, 10))
ax1.set_xlabel("Iteration Step (%)", fontsize=11, fontweight="bold")
ax1.set_ylabel("Loss", fontsize=11, fontweight="bold")
ax1.set_title("(a) Training and validation loss", y=-0.26, fontsize=11)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.tick_params(direction="in", top=False, right=False, length=4, width=1.0)
ax1.legend(frameon=False, loc="upper right", fontsize=10)

ax2.plot(val_x, val_miou_s, color="#377eb8", linewidth=1.5, label="Evaluation Metric mIoU")
ax2.set_xlim(0, 100)
ax2.set_ylim(70, 81)
ax2.set_xticks(range(0, 101, 10))
ax2.set_xlabel("Iteration Step (%)", fontsize=11, fontweight="bold")
ax2.set_ylabel("mIoU (%)", fontsize=11, fontweight="bold")
ax2.set_title("(b) Evaluation metric mIoU", y=-0.26, fontsize=11)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.tick_params(direction="in", top=False, right=False, length=4, width=1.0)
ax2.legend(frameon=False, loc="lower right", fontsize=10)

plt.savefig(os.path.join(out_dir, "SCI_loss_and_miou_v3.png"), bbox_inches="tight", dpi=600)
plt.savefig(os.path.join(out_dir, "SCI_loss_and_miou_v3.pdf"), bbox_inches="tight")
plt.close()
print("Saved SCI plots successfully.")
