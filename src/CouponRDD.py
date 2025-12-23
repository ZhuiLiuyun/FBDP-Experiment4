from pyspark import SparkConf, SparkContext
import csv

def main():
    conf = SparkConf().setAppName("CouponRDD")
    sc = SparkContext(conf=conf)

    input_path = "file:///home/mininet/fbdp/Experiment4/data/ccf_online_stage1_train.csv"

    coupon_output = "file:///home/mininet/fbdp/Experiment4/output/coupon_usage_result"
    merchant_output = "file:///home/mininet/fbdp/Experiment4/output/online_consumption_table"


    lines = sc.textFile(input_path)
    header = lines.first()

    header_fields = next(csv.reader([header]))
    idx = {name: i for i, name in enumerate(header_fields)}

    records = (
        lines
        .filter(lambda line: line != header)
        .map(lambda line: next(csv.reader([line])))
    )

    # =====================================================
    # 任务 1：统计优惠券使用次数（正样本）
    # =====================================================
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

    print("===== Top 10 Coupons =====")
    for cid, cnt in coupon_sorted.take(10):
        print(f"{cid} {cnt}")

    # =====================================================
    # 任务 2：商家三类样本统计
    # =====================================================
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

    merchant_stat = (
        records
        .map(merchant_stat_func)
        .filter(lambda x: x is not None)
        .reduceByKey(
            lambda a, b: (a[0] + b[0], a[1] + b[1], a[2] + b[2])
        )
        .sortByKey()
    )

    merchant_stat.coalesce(1) \
        .map(lambda x: f"{x[0]} {x[1][0]} {x[1][1]} {x[1][2]}") \
        .saveAsTextFile(merchant_output)

    print("\n===== First 10 Merchants =====")
    for m in merchant_stat.take(10):
        print(f"{m[0]} {m[1][0]} {m[1][1]} {m[1][2]}")
    merchant_list = merchant_stat.collect()
    with open(merchant_output_dir, "w", newline='') as f:
        writer = csv.writer(f)
        # 写表头
        writer.writerow(["Merchant_id", "neg_sample", "normal_sample", "pos_sample"])
        # 写数据
        for m in merchant_list:
            writer.writerow([m[0], m[1][0], m[1][1], m[1][2]])

    sc.stop()
if __name__ == "__main__":
    main()
