# 模型层间AGOP：先特征几何，再事件选择

**完成8个真实输入位置×可达输出的32组AGOP；没有把输入固定为事件gate。**

先完成并封存[阶段一报告](STAGE1_REPORT_ZH.md)，之后才构造与评价事件选择。模型、梯度、事件映射、选择和评价的源文件与结果都有哈希锁。

18个查询：每个cutoff3个开发、3个验证，共9+9。均未参加之前24例gate sweep，但在更早的memory研究中出现过。每例8事件保留3个，评价时从零memory真实重放，邻域也删除未保留事件。

开发集事先选中的完整metric组合：**pre_update_memory--probability**。其验证平均概率误差为**0.302708**。验证表按初选误差的描述性第一名为**pre_encoder--probability**；未据此回头调参。

## 结果解读

输入位置确实重要：固定输出pre-logit，top4在pre-encoder空间覆盖59.09%的未参与拟合状态的概率梯度能量，而在decoder输入embedding空间为11.39%。这比较的是各自输入空间中的局部敏感度覆盖，不是跨任务语义质量。

固定输入pre-encoder，输出pre-logit的事件选择保留了更好的pre-logit表示（MSE 15.438），输出logit的对应MSE为17.155；但后者的概率误差更低。两种output优化目标有实际差异，不能只凭概率评价否定172维output。

初选概率误差最低的pre-encoder→logit／probability为0.2867；随机真实replay搜索8次为0.2792。开发预选组合加8次replay后为0.2602，随机搜索17次为0.2630。目前不足以声称AGOP具有稳定的计算成本优势。

## 全部32组事件选择结果

均为与完整历史预测的平均绝对概率差，越低越好。完整metric、top4投影和对角消融使用相同singleton特征映射；“+8”是额外8次事先规定的真实replay选择，不是重新拟合AGOP。

| Input | Output | 开发初选 | 验证初选 | top4 | diagonal | +8 replay |
|---|---|---:|---:|---:|---:|---:|
| 端点待更新消息 | updated_memory | 0.3845 | 0.3337 | 0.3382 | 0.3363 | 0.2944 |
| 端点待更新消息 | embedding | 0.3455 | 0.3270 | 0.3270 | 0.3287 | 0.2721 |
| 端点待更新消息 | prelogit | 0.3511 | 0.3033 | 0.3204 | 0.3252 | 0.2693 |
| 端点待更新消息 | logit | 0.2912 | 0.3032 | 0.3032 | 0.3234 | 0.2694 |
| 端点待更新消息 | probability | 0.2779 | 0.3039 | 0.3039 | 0.3234 | 0.2668 |
| 端点更新前memory | updated_memory | 0.3917 | 0.3437 | 0.3475 | 0.3437 | 0.2911 |
| 端点更新前memory | embedding | 0.3632 | 0.3099 | 0.3175 | 0.3270 | 0.2715 |
| 端点更新前memory | prelogit | 0.3550 | 0.3112 | 0.3112 | 0.3112 | 0.2819 |
| 端点更新前memory | logit | 0.2885 | 0.3207 | 0.3207 | 0.3197 | 0.2628 |
| 端点更新前memory | probability | 0.2752 | 0.3027 | 0.3027 | 0.3189 | 0.2602 |
| 查询时memory | embedding | 0.3587 | 0.3044 | 0.3305 | 0.3294 | 0.2736 |
| 查询时memory | prelogit | 0.3550 | 0.3216 | 0.3255 | 0.3436 | 0.2789 |
| 查询时memory | logit | 0.2958 | 0.2905 | 0.3000 | 0.3232 | 0.2579 |
| 查询时memory | probability | 0.2786 | 0.2905 | 0.2905 | 0.3232 | 0.2512 |
| pre-encoder特征 | neighbor_sum | 0.3723 | 0.3323 | 0.3371 | 0.3653 | 0.2844 |
| pre-encoder特征 | embedding | 0.3666 | 0.3132 | 0.3192 | 0.3380 | 0.2715 |
| pre-encoder特征 | prelogit | 0.3499 | 0.3112 | 0.3220 | 0.3449 | 0.2857 |
| pre-encoder特征 | logit | 0.2819 | 0.2867 | 0.2867 | 0.3080 | 0.2522 |
| pre-encoder特征 | probability | 0.2807 | 0.2867 | 0.2867 | 0.3048 | 0.2522 |
| 编码器fusion输入 | embedding | 0.3646 | 0.3270 | 0.3131 | 0.3227 | 0.2715 |
| 编码器fusion输入 | prelogit | 0.3549 | 0.3112 | 0.3109 | 0.3321 | 0.2856 |
| 编码器fusion输入 | logit | 0.2807 | 0.2875 | 0.2875 | 0.3099 | 0.2493 |
| 编码器fusion输入 | probability | 0.2807 | 0.3157 | 0.3157 | 0.3099 | 0.2628 |
| 节点embedding／decoder输入 | preactivation | 0.3694 | 0.3070 | 0.3070 | 0.3321 | 0.2764 |
| 节点embedding／decoder输入 | prelogit | 0.3549 | 0.3112 | 0.3097 | 0.3390 | 0.2856 |
| 节点embedding／decoder输入 | logit | 0.2807 | 0.2875 | 0.2875 | 0.3142 | 0.2493 |
| 节点embedding／decoder输入 | probability | 0.2807 | 0.3157 | 0.3157 | 0.3124 | 0.2628 |
| decoder激活前 | prelogit | 0.3549 | 0.3112 | 0.3388 | 0.3112 | 0.2856 |
| decoder激活前 | logit | 0.2807 | 0.2875 | 0.2875 | 0.2839 | 0.2493 |
| decoder激活前 | probability | 0.2807 | 0.3157 | 0.3157 | 0.3003 | 0.2628 |
| pre-logit | logit | 0.2803 | 0.2919 | 0.2919 | 0.2839 | 0.2498 |
| pre-logit | probability | 0.2803 | 0.2942 | 0.2942 | 0.3003 | 0.2498 |

## 对照

| 方法 | 验证平均概率误差 |
|---|---:|
| recency | 0.388303 |
| native_lrp_restricted | 0.353750 |
| random_mean | 0.364083 |
| random_search8 | 0.279173 |
| random_search17 | 0.262966 |
| oracle | 0.248501 |

每个输入cut的singleton映射需要9次真实历史重放；AGOP还需要反向计算，partial cut还需要固定输入的侧路径前向。random17只匹配9+8次子集重放数，没有替AGOP免去其他成本。

## 用户提出的组合

**pre-logit wrt pre-encoder features**：J=172×11008，M=11008×11008（精确sum坐标以1720维存储）。平均top4自身梯度覆盖75.58%，概率梯度覆盖59.09%。验证事件初选误差0.311224，top4选择误差0.322047，真实replay校正后0.285683。

AGOP在feature坐标中定义。把删除一个事件后的真实输入特征差dx_e作为映射，再对删除集合的合成特征变化评分；不是先构造event gate Jacobian再换名字。

## 侧路径消融

| Input | Output | 补侧路径 | 不补侧路径 |
|---|---|---:|---:|
| 端点待更新消息 | updated_memory | 0.3337 | 0.3732 |
| 端点待更新消息 | embedding | 0.3270 | 0.3231 |
| 端点待更新消息 | prelogit | 0.3033 | 0.3303 |
| 端点待更新消息 | logit | 0.3032 | 0.3258 |
| 端点待更新消息 | probability | 0.3039 | 0.3366 |
| 端点更新前memory | updated_memory | 0.3437 | 0.3633 |
| 端点更新前memory | embedding | 0.3099 | 0.3603 |
| 端点更新前memory | prelogit | 0.3112 | 0.3770 |
| 端点更新前memory | logit | 0.3207 | 0.3558 |
| 端点更新前memory | probability | 0.3027 | 0.3558 |
| 查询时memory | embedding | 0.3044 | 0.3021 |
| 查询时memory | prelogit | 0.3216 | 0.3064 |
| 查询时memory | logit | 0.2905 | 0.3133 |
| 查询时memory | probability | 0.2905 | 0.3002 |

这个消融区分feature AGOP本身与从feature到event的映射。补偿包括邻域、其他节点状态和更新存在性等路径，但各singleton效应相加仍是近似，不能保证大规模删除准确。

## 解释边界

- 这是层间特征敏感度和当前目标预测保持实验，不是跨任务语义representation或预测准确率实验。
- GRU输入是两端最后一次pending update；没有对全部早期消息逐次反向传播。其他状态在局部导数中固定，在事件映射中单独补偿。
- pre-logit→logit只有一个固定线性方向，几何覆盖容易达到100%；必须和事件结果分开看。
- pre-encoder的完整输入为11008维，保存的是可恢复完整AGOP的因子及精确正交坐标变换，不是只保存对角或8×8事件矩阵。
- 单一训练不稳定的旧checkpoint、18个复用研究查询、三个共享历史cutoff、8事件池。验证表第一名是描述性结果；只有开发预选者是预先选定的检查对象。
- 保留原生100事件批次、last消息聚合、graph-sum padding行为；没有为提高结果而修改原模型。

## 证据与复现

[阶段一全部数值](geometry_per_case.csv) · [阶段一预测敏感度图](geometry_probability_capture.png) · [事件选择图](event_selection.png)

[逐查询结果](validation_per_case.csv) · [cutoff分组](validation_by_cutoff.csv) · [配对比较](PAIRED.json) · [协议](PROTOCOL.md) · [README](README.md)

geometry/*.npz保存每个input/output的5个实际Jacobian因子、输出值和top4特征向量；states/*.npz保存原始层输入、全历史参考输出及状态；selections/*.json保存完整矩阵映射、所有集合评分和封存选择；outcomes/*.npz保存256种真实事件历史输出。

原始AGOP定义背景：https://arxiv.org/abs/2212.13881；原生模型／解释器参照：https://arxiv.org/abs/2607.07716。本轮不声称RFM训练、方法新颖性或SOTA。

## 补充审计与评价边界

保留全部8个候选事件时，与完整历史的平均概率差已经是0.288434；穷举keep3的oracle为0.248501。这里从零memory重放小事件集，并非在完整历史中仅删除5个事件。

上表统一评价概率保持，不代表全部内部表示都更好。[各方法选择后全部输出的MSE](selection_output_fidelity.csv)是描述性补充；只能在同一输出列内比较，不能跨量纲排名。

selections中的mapped_event_metric只含feature变化经Jacobian传播的二次项；partial cut的侧路径补偿包含在集合scores中。对角消融仅移除feature二次交叉项并保留原仿射项，因此不保证是非负完整距离。

各cut复用同一批历史重放；原生LRP使用之前保存的解释，本轮没有重测其生成成本。

四个计算阶段合计517.0秒，峰值RSS 1.59 GiB；保存4608种原生历史输出，另做72次重复replay，最大差异0.000e+00。计时不含旧checkpoint训练、旧全历史参考／LRP及报告生成。详见[运行审计](EXECUTION_AUDIT.json)。
