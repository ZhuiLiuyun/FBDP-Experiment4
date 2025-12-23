# 实验四
## Spark安装
1.首先在https://spark.apache.org/downloads.html 下载了3.5.7的spark并上传到虚拟机里
```
scp -P 2224 C:\Users\Lenovo\Downloads\spark-3.5.7-bin-hadoop3.tgz mininet@127.0.0.1:/home/mininet/
```
2.解压spark文件
```
cd /usr/local
sudo tar -zxvf /home/mininet/spark-3.5.7-bin-hadoop3.tgz
sudo mv spark-3.5.7-bin-hadoop3 spark
```
3.设置环境变量
```
vim ~/.bashrc
export SPARK_HOME=/usr/local/spark
export PATH=$PATH:$SPARK_HOME/bin:$SPARK_HOME/sbin
source ~/.bashrc
```
验证：
![alt text](screenshot/验证安装.png)
4.配置spark使其能与hadoop集成
![alt text](screenshot/配置.png)
5.启动spark的Master和一个Worker
```
start-master.sh
start-worker.sh spark://localhost:7077
```
![alt text](screenshot/启动.png)

## 任务⼀：Spark RDD编程
1. 统计优惠券发放数量： 使用 `ccf_online_stage1_train` 统计每种优惠券的被使⽤次数，并按数量降序排列输出，完整结果以附件形式给出，实验报告中给出前十名优惠券的结果。
输出格式：`<Coupon_id> <总使⽤次数>`
核心代码：
```
    used_coupon = records.filter(
        lambda x: x[idx["Coupon_id"]] != "null"
        and x[idx["Date"]] != "null"
    )

    coupon_sorted = (
        used_coupon
        .map(lambda x: (x[idx["Coupon_id"]], 1))
        .reduceByKey(lambda a, b: a + b)
        .sortBy(lambda x: x[1], ascending=False)
    )

    coupon_sorted.coalesce(1) \
        .map(lambda x: f"{x[0]} {x[1]}") \
        .saveAsTextFile(coupon_output)
```
运行截图：
![alt text](screenshot/1-1.png)
2. 查询指定商家优惠券使用情况： 使⽤ `ccf_online_stage1_train` 统计每个商家的优惠券使用情况，分为负样本、普通消费和正样本三种，按照 Mechant_id 升序排序并将结果存储在新表` online_consumption_table `中，实验报告中给出前十行结果。
输出格式：`<Mechant_id> <负样本数量> <普通消费数量> <正样本数量>`
核心代码：
```
    def merchant_stat_func(x):
        merchant = x[idx["Merchant_id"]]
        coupon = x[idx["Coupon_id"]]
        date = x[idx["Date"]]

        if date == "null" and coupon != "null":
            return (merchant, (1, 0, 0))   # 负样本
        elif date != "null" and coupon == "null":
            return (merchant, (0, 1, 0))   # 普通消费
        elif date != "null" and coupon != "null":
            return (merchant, (0, 0, 1))   # 正样本
        else:
            return None
```
运行截图：
![alt text](screenshot/1-2.png)

## 任务⼆：SPARK SQL编程
1. 优惠券使用时间分布统计： 根据 `ccf_offline_stage1_train` 表中数据，统计每一种优惠券被使用时间位于一个月的上中下旬。给出每一种优惠券被使用时间的分布
输出格式：`<Coupon_id> <上旬被使用概率> <中旬被使用概率> <下旬被使用概率>`
注：这里的数据采取保留两位小数四舍五入
核心代码：
```
coupon_csv_path = "file:///home/mininet/fbdp/Experiment4/data/ccf_offline_stage1_train.csv"
df_coupon = spark.read.csv(coupon_csv_path, header=True)

df_used = df_coupon.filter((col("Coupon_id").isNotNull()) & (col("Date").isNotNull()))

df_used = df_used.withColumn("Day", col("Date").substr(7,2).cast(IntegerType()))
df_used = df_used.withColumn(
    "Period",
    when(col("Day") <= 10, "first")
    .when(col("Day") <= 20, "middle")
    .otherwise("last")
)
df_period_count = df_used.groupBy("Coupon_id", "Period").agg(count("*").alias("cnt"))
df_total = df_used.groupBy("Coupon_id").agg(count("*").alias("total"))
df_prob = df_period_count.join(df_total, "Coupon_id")
df_prob = df_prob.withColumn("prob", col("cnt") / col("total"))
df_prob = df_prob.withColumn("prob", round(col("prob"), 2))
df_prob_pivot = df_prob.groupBy("Coupon_id").pivot("Period", ["first","middle","last"]).sum("prob").fillna(0)
df_prob_pivot = df_prob_pivot.withColumn("first", round(col("first"), 2)) \
                             .withColumn("middle", round(col("middle"), 2)) \
                             .withColumn("last", round(col("last"), 2))
```
运行截图：
![alt text](screenshot/2-1.png)
2. 商家正样本比例统计： 根据 online_consumption_table 表中数据，按正样本比例对商家排序，给出正样本比例最高的前十个商家。
输出格式：`<Merchant_id> <正样本比例> <正样本数量> <总样本数量>`
核心代码：
```
merchant_csv_path = "file:///home/mininet/fbdp/Experiment4/output/online_consumption_table"
df_online = spark.read.csv(merchant_csv_path, sep=" ", header=False)
df_online = df_online.toDF("Merchant_id", "neg_sample", "normal_sample", "pos_sample")

# 转整型并计算总样本和正样本比例
df_online = df_online.withColumn("neg_sample", col("neg_sample").cast(IntegerType())) \
                     .withColumn("normal_sample", col("normal_sample").cast(IntegerType())) \
                     .withColumn("pos_sample", col("pos_sample").cast(IntegerType())) \
                     .withColumn("total", col("neg_sample") + col("normal_sample") + col("pos_sample")) \
                     .withColumn("pos_ratio", round(col("pos_sample") / col("total"),2))
```
运行截图：
![alt text](screenshot/2-2.png)

## 任务三：SPARK MLlib 编程
使用 Spark MLlib 提供的机器学习模型，预测用户在2016年7月领取优惠券后15天以内的使用情况。
输出格式：`<User_id>,<Merchant_id>,<Coupon_id>,<prediction>,<days_diff>,<Discount_type>`
核心代码：
```
df = df.withColumn("Date_received", unix_timestamp("Date_received", "yyyyMMdd").cast("timestamp"))
df = df.withColumn("Date", unix_timestamp("Date", "yyyyMMdd").cast("timestamp"))
df = df.withColumn("days_diff", datediff("Date", "Date_received"))
df = df.withColumn("label", (col("Date").isNotNull() & col("Coupon_id").isNotNull()).cast("int"))
df = df.withColumn("Discount_type", 
                   when(col("Discount_rate") == "fixed", "fixed")
                   .when(col("Discount_rate").rlike("^[0-9]+:[0-9]+"), "full_reduction")
                   .otherwise("discount"))

# 处理缺失值（如果存在）
df = df.fillna({"days_diff": 0, "Discount_type": "unknown"})  # 填充缺失值
indexer = StringIndexer(inputCol="Discount_type", outputCol="Discount_type_index")
encoder = OneHotEncoder(inputCol="Discount_type_index", outputCol="Discount_type_onehot")
assembler = VectorAssembler(inputCols=["days_diff", "Discount_type_onehot"], outputCol="features")
lr = LogisticRegression(featuresCol="features", labelCol="label")
pipeline = Pipeline(stages=[indexer, encoder, assembler, lr])
train_data, test_data = df.randomSplit([0.8, 0.2], seed=1234)
model = pipeline.fit(train_data)
predictions = model.transform(test_data)
evaluator = BinaryClassificationEvaluator(labelCol="label")
accuracy = evaluator.evaluate(predictions)
```
由运行结果看来，大部分领取优惠券并使用的用户更倾向于在领取到优惠券的当天将优惠券使用完毕