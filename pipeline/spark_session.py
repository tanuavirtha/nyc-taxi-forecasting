from pyspark.sql import SparkSession

def get_spark_session():
    spark = SparkSession.builder \
        .appName("NYC Taxi Demand Forecasting") \
        .config("spark.driver.memory", "4g") \
        .config("spark.executor.memory", "4g") \
        .config("spark.sql.shuffle.partitions", "8") \
        .config("spark.driver.extraJavaOptions", "-Duser.timezone=UTC") \
        .config("spark.executor.extraJavaOptions", "-Duser.timezone=UTC") \
        .config("spark.sql.parquet.enableVectorizedReader", "false") \
        .config("spark.sql.legacy.timeParserPolicy", "LEGACY") \
        .config(
            "spark.jars.packages",
            "org.postgresql:postgresql:42.6.0"
        ) \
        .master("local[*]") \
        .getOrCreate()

    spark.sparkContext.setLogLevel("ERROR")
    print("✅ Spark session started successfully")
    print(f"   Spark version: {spark.version}")
    return spark
