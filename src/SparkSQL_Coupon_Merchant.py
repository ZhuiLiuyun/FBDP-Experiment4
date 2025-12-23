from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, when,round
from pyspark.sql.types import IntegerType, DecimalType

spark = SparkSession.builder.appName("Task2_SparkSQL").getOrCreate()

# =========================
# 任务 1：优惠券使用时间分布统计
# =========================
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
print("=== 优惠券使用时间分布前10行 ===")
df_prob_pivot.show(10, truncate=False)
output_task1_path = "file:///home/mininet/fbdp/Experiment4/output/coupon_prob"
df_prob_pivot.select(
    "Coupon_id", "first", "middle", "last"
).coalesce(1).write.csv(output_task1_path, header=True, mode="overwrite")
# =========================
# 任务 2：商家正样本比例统计
# =========================
merchant_csv_path = "file:///home/mininet/fbdp/Experiment4/output/online_consumption_table"
df_online = spark.read.csv(merchant_csv_path, sep=" ", header=False)
df_online = df_online.toDF("Merchant_id", "neg_sample", "normal_sample", "pos_sample")

# 转整型并计算总样本和正样本比例
df_online = df_online.withColumn("neg_sample", col("neg_sample").cast(IntegerType())) \
                     .withColumn("normal_sample", col("normal_sample").cast(IntegerType())) \
                     .withColumn("pos_sample", col("pos_sample").cast(IntegerType())) \
                     .withColumn("total", col("neg_sample") + col("normal_sample") + col("pos_sample")) \
                     .withColumn("pos_ratio", round(col("pos_sample") / col("total"),2))

# 排序取前10
df_top10 = df_online.orderBy(col("pos_ratio").desc()).limit(10)
output_task2_path = "file:///home/mininet/fbdp/Experiment4/output/top10_merchants"
df_top10.select("Merchant_id", "pos_ratio", "pos_sample", "total").coalesce(1).write.csv(
    output_task2_path, header=True, mode="overwrite"
)
print("=== 正样本比例前10商家 ===")
df_top10.select("Merchant_id", "pos_ratio", "pos_sample", "total").show(10, truncate=False)

spark.stop()
