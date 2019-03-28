
### 输入处理  
  先要读入数据，并对原始数据进行处理  
  例如，当要处理的样本是：
  ```
   如何得知关闭借呗      想永久关闭借呗        0
  ```
  * 首先会将两个句子切分成字数组
  ```
  如 何 得 知 关 闭 借 呗 
  想 永 久 关 闭 借 呗
  ```
  * 然后将两个切分后的句子，按照如下的方式拼接
    ```
    [CLS] 如 何 得 知 关 闭 借 呗 [SEP] 想 永 久 关 闭 借 呗 [SEP]
    ```
  > * [CLS] 是一个特殊分隔符表示每个样本的开头  
  > * [SEP] 是样本中每个句子的结束标记符  
  > * 拼接后的样本长度是len(A)+len(B)+3, 是因为加上了[CLS]和[SEP]特殊标识符的,3指的是1个[CLS]和2个[SEP]  
  > * 模型中，会指定最大样本长度LEN（本次实验中指定的是30），也就两个句子长度和不能超过LEN ，len(A)+len(B)<=LEN  
  > * 超出最大长度的部分会被截取，截取策略是：描述起来有点复杂(可以咨询我）

  然后继续对输入数据进行处理，将内容数字化
  * 字数组转化为字的索引数组
    > * 所有的样本会被转化为固定长度（LEN+3）的索引数组  
    > * [CLS]的索引是101,[SEP]的索引是102，具体想要看某个字符的索引，请查看chinese_L-12_H-768_A-12中vocab.txt文件  
    > * 不够最大样本长度的部分会被补0
  ```
  input_ids: 101 1963 862 2533 4761 1068 7308 955 1446 102 2682 3719 719 1068 7308 955 1446 102 0 0 0 0 0 0 0 0 0 0 0 0 0 0
  ```
  * 对input进行mask操作,样本有效部分是1，无效部分是0,0表示在训练时不会被关注
  ```
  input_mask: 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0
  ```
  * 对两个句子进行分割，属于第一个句子是0，属于第二个句子的是1，不足部分也填0
  ```
  segment_ids: 0 0 0 0 0 0 0 0 0 0 1 1 1 1 1 1 1 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0
  ```
  * input_ids,input_mask,segment_ids都会最为Bert模型的输入
  ```
        model = modeling.BertModel(
            config=bert_config,
            is_training=is_training,
            input_ids=input_ids,
            input_mask=input_mask,
            token_type_ids=segment_ids,
            use_one_hot_embeddings=use_one_hot_embeddings)
  ```
### 模型结构
  * 获取Encoder部分的最后输出
  * 对Encoder的输出进行0.1的drop
  * drop后的结果后边接一层全连接层
  * 全连接层后边接SoftMax(二分类的softmax)
  ```
            # 10% 的drop概率
            output_layer = tf.nn.dropout(output_layer, keep_prob=0.9)
            # 全连接层
            logits = tf.matmul(output_layer, output_weights, transpose_b=True)
            logits = tf.nn.bias_add(logits, output_bias)
            # 通过softmax计算相似和相似的概率
            # 因为是相似度问题是二分类问题，所以每个样本通过softmax后有两个结果，分别是相似的概率和不相似的概率，两者之和为1
            probabilities = tf.nn.softmax(logits, axis=-1)
  ```
### Loss函数
用softmax loss的方式计算损失值，二分类的softmax相当于交叉熵
```
            log_probs = tf.nn.log_softmax(logits, axis=-1)
            one_hot_labels = tf.one_hot(labels, depth=num_labels, dtype=tf.float32)
            per_example_loss = -tf.reduce_sum(one_hot_labels * log_probs, axis=-1)
            loss = tf.reduce_mean(per_example_loss)
```
### 优化方法
优化算法用的速度较快的Adam算法
```
  optimizer = AdamWeightDecayOptimizer(
      learning_rate=learning_rate,
      weight_decay_rate=0.01,
      beta_1=0.9,
      beta_2=0.999,
      epsilon=1e-6,
      exclude_from_weight_decay=["LayerNorm", "layer_norm", "bias"])
```
