# 模型设计说明

这份说明主要想把一件事讲清楚：现在这套模型不是为了追新结构临时拼出来的，它的出发点和 [thuthesis-example.pdf](/root/shared-nvme/Uncertainty/thuthesis-example.pdf) 这篇论文前面的研究思路是连着的。论文前面其实已经把问题说得很清楚了。伪造语音检测真正难的地方，不只是把真假分开，而是要同时面对三件事：一是伪造方式很多，单一模型经常不稳定；二是很多方法虽然能给出结果，但过程太黑盒，不太容易解释；三是新的伪造类型一直在出现，系统不能每来一点新东西就推倒重来。后面第 3 章、第 4 章、第 5 章，其实就是围着这三件事一层一层往下走的。

如果把当前代码放回这条线里看，会更容易理解。模型结构本身，主要延续的是论文第 3 章“多模型层级选择”的思路；增量训练方式，主要延续的是第 5 章“结构上可增量”的思路；至于第 4 章强调的那种“不要只是做一个黑盒二分类器，而要尽量保留证据和过程”的想法，在现在这版实现里没有被原封不动地照搬下来，但还是留了一部分痕迹，比如每个分支自己的输出、不确定性，以及最后融合时的门控权重。换句话说，现在这套系统更像是把论文里的主线，用一套更现代、也更方便训练的神经网络方式重新落了一遍地。

当前模型的主体是 [FreshFourChannelMoE](/root/shared-nvme/Uncertainty/fresh_moe_asv/model.py#L344)。从名字就能看出来，它不是一个单路模型，而是四路并行的 expert，再加一个负责选择和融合的 router。之所以没有继续沿着“一个 backbone 直接做到底”的思路往下走，原因其实和论文第 3 章是一样的。伪造语音的痕迹不是只长在一个地方。有的异常更像是长时间依赖上的不自然，有的会出现在频谱纹理上，有的更像是压缩后的时频结构出了问题，还有一些很细的痕迹只有回到原始波形里才容易被看见。既然不同伪造算法暴露出来的问题层次不一样，那让一个模型去同时盯住所有层面，本身就不太现实。所以更自然的做法，是把任务拆开，让不同分支分别看它们更擅长的那一类线索。

这一点在代码里也体现得很直接。第一路 expert 用的是 `XLSR + GAM`，实现见 [model.py:357](/root/shared-nvme/Uncertainty/fresh_moe_asv/model.py#L357)。这一路更偏向高层语音表示，能利用自监督语音模型学到的上下文信息，对长时间范围里的结构变化更敏感。第二路 expert 用的是 `LogSpectrogram + ResNet18`，实现见 [model.py:364](/root/shared-nvme/Uncertainty/fresh_moe_asv/model.py#L364)。这一路的思路比较直接，就是把频谱图当成二维模式来建模，去看局部纹理、能量分布和一些频谱上的细节异常。第三路是 `DCT + BiGRU`，实现见 [model.py:370](/root/shared-nvme/Uncertainty/fresh_moe_asv/model.py#L370)。它不是单纯重复频谱建模，而是把时频信息压缩成更紧凑的表示，再交给双向 GRU 去建模时序变化，等于是在频谱和波形之间多加了一个更抽象但也更稳定的观察层。第四路是 `RawNet + Sinc`，实现见 [model.py:375](/root/shared-nvme/Uncertainty/fresh_moe_asv/model.py#L375)。这一支直接处理原始波形，比较适合看一些低层细节，比如局部波形形态、频带响应、拼接或者重采样带来的微小异常。这样做的核心意思很简单：不是说四个模型越多越好，而是希望它们各自盯住不同类型的伪造线索，把论文里“多维度观察伪造特性”的想法真正落到结构里。

不过，只有四个 expert 还不够。因为四个 expert 并行之后马上会碰到一个新问题：对同一条语音，到底该更信哪一支？如果最后只是把四个分支简单平均，那本质上还是在假设这四个分支对所有样本都同样可靠，这和论文第 3 章想解决的“动态选择”问题其实是冲突的。所以当前模型里专门放了一个 router，定义在 [model.py:380](/root/shared-nvme/Uncertainty/fresh_moe_asv/model.py#L380)。router 的输入并不只是四个分支的 embedding，还把每个分支的不确定性一起拼了进去，见 [model.py:448](/root/shared-nvme/Uncertainty/fresh_moe_asv/model.py#L448)。这样做的意思是，系统最后不只是在看“每一路学到了什么”，也在看“每一路现在到底有多确定”。从建模角度说，这一步其实很重要，因为真实任务里经常会出现这样的情况：某个分支确实给出了很强的响应，但它对这个输入本身并没有那么有把握。如果没有不确定性这一层信息，融合阶段就容易被单个分支带偏。

目前代码里保留了四种融合方式，分别是 `soft_moe`、`hard_top1_moe`、`sparse_top2_moe` 和 `uncertainty_aware_moe`，对应实现见 [model.py:407](/root/shared-nvme/Uncertainty/fresh_moe_asv/model.py#L407)。这几种方式不是为了把消融实验做得好看，而是因为它们代表的是四种不同的选择假设。`soft_moe` 的意思是四个分支都可能有用，只是权重不同；`hard_top1_moe` 更激进一些，认为当前样本主要只该由一个 expert 决定；`sparse_top2_moe` 介于两者之间，允许两个最重要的 expert 一起起作用；`uncertainty_aware_moe` 则是在 router 偏好的基础上，再额外把不确定性放进来，尽量减少不稳定分支对最终结果的影响。从论文脉络上说，这一部分其实就是把“层级选择”写成了一个可以学习、也可以切换策略的动态融合模块。

这里还要说一下为什么每个 expert 不只是输出一个 embedding，而是先经过一个 evidential head，给出概率和不确定性，定义在 [model.py:54](/root/shared-nvme/Uncertainty/fresh_moe_asv/model.py#L54)。如果只从工程角度讲，最直接的解释是这样更方便做 uncertainty-aware routing；但如果放回论文语境里看，这一步还有另外一层意义。论文第 4 章一直在强调，检测系统最好不要只留下一个“真”或者“假”的硬结果，而要尽量保留中间判断过程里的信息。现在这版模型虽然没有真的做成一组显式的“证伪检测器”，但每一路分支的输出、置信程度和最后门控权重，至少把决策前的一部分状态保留下来了。所以它和第 4 章不是完全一样的方法形式，但在思路上没有完全断开。

分类头为什么最后换成 OCSoftmax，也和这个思路有关。对应实现是 [OCSoftmaxHead](/root/shared-nvme/Uncertainty/fresh_moe_asv/model.py#L309)。伪造语音检测和普通封闭集分类不完全一样。很多时候我们并不是单纯想要一个分类准确率，而是更关心最后的分数边界是不是稳定，阈值是不是好调，部署时能不能根据业务目标去权衡 precision 和 missing rate。OCSoftmax 在这方面更顺手一些，因为它是在余弦空间里建边界，最终分数也更适合拿来做阈值控制。从论文的角度说，第 4 章虽然讲的是多检测器和高置信检测，不是原样的 OCSoftmax，但两者背后的想法是相通的，都是希望最后的决策不是一个很难解释、也很难调节的黑盒分类输出，而是一个更可控的检测分数。

损失函数的设计也不是随手搭的。当前训练时并不是只优化融合后的输出，而是同时优化 fused loss 和 expert loss，定义在 [model.py:472](/root/shared-nvme/Uncertainty/fresh_moe_asv/model.py#L472)。如果只盯着最后融合结果去训，最容易出现的问题就是 expert 慢慢退化成中间特征提取器，最后真正有用的其实只剩下 router 和某一两支强分支。这样一来，表面上还是 MoE，实际上已经失去了“多视角协同”的意义。所以这里加 expert loss，就是想逼着每一路分支都保留一定的独立判别能力。另外还有一个 `balance_loss`，见 [model.py:456](/root/shared-nvme/Uncertainty/fresh_moe_asv/model.py#L456)，目的就是防止 gate 长期塌到某一个 expert 上。否则模型虽然写成了四路，最后可能永远只用其中一路，那就偏离论文第 3 章原本要解决的问题了。

如果只说到这里，这套系统还只是“多模型检测”。真正让它和论文第 5 章连起来的，是增量训练器 [train_incremental_fresh_moe_asv.py](/root/shared-nvme/Uncertainty/scripts/train_incremental_fresh_moe_asv.py)。论文第 5 章讲得很明白，问题不在于模型能不能在当前数据上训好，而在于新的伪造类型不断出现以后，系统是不是还能够往前长，而不是每次都把旧知识洗掉重来。当前训练脚本的第一步，就是把整个任务写成阶段式协议，见 [train_incremental_fresh_moe_asv.py:204](/root/shared-nvme/Uncertainty/scripts/train_incremental_fresh_moe_asv.py#L204)。这里不是把所有数据一次性混起来，而是把 2019 和 2021 的攻击类型拆成多个阶段，让系统一段一段地接触新知识。这么做的目的不是故意把训练搞复杂，而是为了让灾难性遗忘问题真的暴露出来，这样后面的增量设计才有意义。

接下来是 replay buffer，定义在 [train_incremental_fresh_moe_asv.py:45](/root/shared-nvme/Uncertainty/scripts/train_incremental_fresh_moe_asv.py#L45)。这个设计其实很好理解。系统到了新阶段，如果训练时眼里只有新数据，那旧攻击类型的表现很容易一下掉下去。replay 的作用就是把旧阶段的一部分样本留在训练里，哪怕不多，也能让模型不断重新看到旧知识。这个做法比较朴素，但在增量学习里很常见，因为它的思路和人类学习也比较接近，不是完全丢掉以前的东西，而是在学新东西的时候时不时回顾旧内容。

更关键的一步，是阶段 0 之后冻结四个 experts，只更新 router 和 heads，见 [train_incremental_fresh_moe_asv.py:289](/root/shared-nvme/Uncertainty/scripts/train_incremental_fresh_moe_asv.py#L289)。这一步其实很能体现论文第 5 章的味道。因为第 5 章的重点不是“如何把所有参数都继续训下去”，而是“如何让系统在结构上接纳新知识，同时尽量不破坏旧知识”。现在这版实现里，四个 expert 更像是相对稳定的特征提取基础，router 和 heads 则更像是后面的决策层。到了后续阶段，如果还继续大幅更新 experts，旧知识会被改得很厉害，系统容易失去之前已经学到的稳定表征。所以把 experts 冻住，只让决策层继续适应新阶段，实际上是在用一种更稳的方式做增量吸收。严格地说，这和论文第 5 章里“增加新知识单元”的写法不完全一样，但方向是一致的，都是在尽量避免全局重构。

脚本里还保留了 teacher distillation，相关实现见 [train_incremental_fresh_moe_asv.py:396](/root/shared-nvme/Uncertainty/scripts/train_incremental_fresh_moe_asv.py#L396) 和 [train_incremental_fresh_moe_asv.py:445](/root/shared-nvme/Uncertainty/scripts/train_incremental_fresh_moe_asv.py#L445)。这一步可以理解成在 replay 之外再加一道保险。因为 replay 只能保留有限的旧样本，不可能把旧阶段的分布完整还原出来，所以再用旧模型去约束一下新模型的行为，能在一定程度上减轻漂移。它更像是对论文第 5 章“结构可增量”思路的工程补强，而不是另一条完全独立的研究主线。

把这些部分合在一起看，现在这套系统的定位其实比较清楚。它并不是把论文的三章内容机械拼在一起，而是沿着论文已经搭好的问题链条往前推了一步。第 3 章关心的是怎么在多样化伪造语音面前保持稳定检测，所以这里有四路 expert 和 router。第 4 章关心的是过程里要尽量保留证据和置信信息，所以这里保留了 per-expert 输出、不确定性和门控权重。第 5 章关心的是系统遇到新型伪造以后还能不能继续学，所以这里用了阶段式协议、replay、冻结 experts 和可选 distillation。这样看下来，现在这版模型最准确的说法应该是：它以论文第 3 章的方法思想为主体，以第 5 章的增量目标为训练框架，同时吸收了第 4 章中一部分关于中间证据和高置信决策的考虑。

最后还要补一句，模型结构和最终部署策略不是一回事。模型回答的是“得分怎么学出来”，但真正落到业务上，还要回答“阈值怎么设”。在 [聚合](/root/shared-nvme/Uncertainty/聚合) 这组数据上，你给出的目标是尽量不要把真实语音判错，所以最后选择的阈值就不能再按照 `precision = 100%` 的思路去设，而是要往低 missing rate 的方向去偏。基于 [结果.xlsx](/root/shared-nvme/Uncertainty/结果.xlsx) 的标签和现有自定义集得分文件，我们最后给出的推荐是 `inc_scheme3_sparse_top2_moe` 配合阈值 `-0.3016`。在这 `114` 条样本上，它的真实语音正确率是 `97.30%`，也就是 `74` 条真里判对 `72` 条，只错 `2` 条；合成语音正确率是 `2.50%`，也就是 `40` 条 AI 里只拦住 `1` 条。这个结果不算强拦截，但和你的目标是一致的，因为这一步追求的不是“把所有可疑样本都卡住”，而是先尽量少伤真样本。

总的来说，如果把 [thuthesis-example.pdf](/root/shared-nvme/Uncertainty/thuthesis-example.pdf) 当成研究主线来看，当前这套模型并没有偏题。它还是沿着“多样化伪造语音下的稳定检测”“检测过程里尽量保留可解释线索”“系统在新攻击类型出现后仍然能继续学习”这三条线往前走的。只是到了现在这一步，这些想法不再只是停留在章节标题和概念描述上，而是被写成了一个可以训练、可以评测、也可以拿去部署调阈值的具体系统。

