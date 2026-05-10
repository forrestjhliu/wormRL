# TODO

## 1.Data

    1.PCA

## 2.Traning

    1. 训练指标

    2. 训练日志保存

    3. 训练参数

* **从网络接受最新一帧分析结果并显示**[https://github.com/Wenlab/CBMI-pipeline-python/blob/2bdae28988fe7a7c1c466fd26bfe0e497df5cdad/closeloop/onling_show_data.py](https://github.com/Wenlab/CBMI-pipeline-python/blob/2bdae28988fe7a7c1c466fd26bfe0e497df5cdad/closeloop/onling_show_data.py)
* **向labjack发送控制指令,控制激光器(0起始,7号下标的通道表示对激光器的控制,其余通道保持0即可)**[https://github.com/Wenlab/CBMI-pipeline-python/blob/2bdae28988fe7a7c1c466fd26bfe0e497df5cdad/closeloop/send_labjack_protocol.py](https://github.com/Wenlab/CBMI-pipeline-python/blob/2bdae28988fe7a7c1c466fd26bfe0e497df5cdad/closeloop/send_labjack_protocol.py)
* **向网络发布虚拟的分析结果用于测试**[https://github.com/Wenlab/CBMI-pipeline-python/blob/2bdae28988fe7a7c1c466fd26bfe0e497df5cdad/debug/replay_zmq_messages_with_drop.py](https://github.com/Wenlab/CBMI-pipeline-python/blob/2bdae28988fe7a7c1c466fd26bfe0e497df5cdad/debug/replay_zmq_messages_with_drop.py)
* **用来给信号降噪的类:**[https://github.com/Wenlab/CBMI-pipeline-python/blob/2bdae28988fe7a7c1c466fd26bfe0e497df5cdad/result_analyze/filter.py#L365](https://github.com/Wenlab/CBMI-pipeline-python/blob/2bdae28988fe7a7c1c466fd26bfe0e497df5cdad/result_analyze/filter.py#L365)
