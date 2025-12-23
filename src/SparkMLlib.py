from pyspark.sql import SparkSession
from pyspark.sql.functions import col, unix_timestamp, datediff, when
from pyspark.ml.feature import VectorAssembler, StringIndexer, OneHotEncoder
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml import Pipeline

# 创建 Spark 会话
spark = SparkSession.builder.appName("O2O_Coupon_Prediction").getOrCreate()
data_path = "file:///home/mininet/fbdp/Experiment4/data/ccf_online_stage1_train.csv"
df = spark.read.csv(data_path, header=True, inferSchema=True)

# 数据清洗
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
print(f"Accuracy: {accuracy}")
predictions_to_save = predictions.select("User_id", "Merchant_id", "Coupon_id", "prediction", "days_diff", "Discount_type")
predictions_to_save.write.option("header", "true").csv("file:///home/mininet/fbdp/Experiment4/output/predictions")

# 停止Spark会话
spark.stop()
