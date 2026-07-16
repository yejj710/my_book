## 日志中打印大量模型预测结果，干扰分析

eval 阶段会在这里打结果：openicl_eval.py (line 308)

`self.logger.warning( f"result['details'] : {result['details']}")`
它会把 format_details() 组装出来的完整 result['details'] 打进日志，里面包含：

* prompt
* origin_prediction
* predictions
* references
* correct

 直接注释掉即可

