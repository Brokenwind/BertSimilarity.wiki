### 首先先梳理一下整个流程
- 输入处理
先要读入数据，并对原始数据进行处理
```
    def get_train_examples(self, data_dir):
        file_path = os.path.join(data_dir, 'train.csv')
        train_df = pd.read_csv(file_path, encoding='utf-8')
        train_data = []
        for index, train in enumerate(train_df.values):
            guid = 'train-%d' % index
            text_a = tokenization.convert_to_unicode(str(train[0]))
            text_b = tokenization.convert_to_unicode(str(train[1]))
            label = str(train[2])
            train_data.append(InputExample(guid=guid, text_a=text_a, text_b=text_b, label=label))
        return train_data

```
然后对输入数据进行，
```
INFO:tensorflow:tokens: [CLS] 如 何 得 知 关 闭 借 呗 [SEP] 想 永 久 关 闭 借 呗 [SEP]
INFO:tensorflow:input_ids: 101 1963 862 2533 4761 1068 7308 955 1446 102 2682 3719 719 1068 7308 955 1446 102 0 0 0 0 0 0 0 0 0 0 0 0 0 0
INFO:tensorflow:input_mask: 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0
INFO:tensorflow:segment_ids: 0 0 0 0 0 0 0 0 0 0 1 1 1 1 1 1 1 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0
INFO:tensorflow:label: 0 (id = 0)
```
- 模型结构
* 获取Encoder部分的最后输出
* Encoder的结果后边接一层全连接层
* 全连接层后边加上一层DropOut，0.1的drop概率
* DropOut后边加上SoftMax(二分类的softmax)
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
- Loss函数
```
            log_probs = tf.nn.log_softmax(logits, axis=-1)
            one_hot_labels = tf.one_hot(labels, depth=num_labels, dtype=tf.float32)
            per_example_loss = -tf.reduce_sum(one_hot_labels * log_probs, axis=-1)
            loss = tf.reduce_mean(per_example_loss)
```
- 优化方法
