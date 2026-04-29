    from pyspark.sql import SparkSession

    spark = SparkSession.builder \
        .appName("AirlineAnalysis") \
        .getOrCreate()

    from pyspark.sql.functions import avg, count, col, desc, when

    df = spark.read.csv("flight_data_2024.csv", header=True, inferSchema=True)

    # Select + rename columns (VERY IMPORTANT)
    df = df.select(
        col("op_unique_carrier").alias("Airline"),
        col("origin").alias("Origin_Airport"),
        col("origin_city_name").alias("Origin_City"),
        col("origin_state_nm").alias("Origin_State"),
        col("dest").alias("Destination_Airport"),
        col("dest_city_name").alias("Destination_City"),
        col("dest_state_nm").alias("Destination_State"),
        col("dep_delay").alias("Departure_Delay"),
        col("arr_delay").alias("Arrival_Delay"),
        col("cancelled").alias("Cancelled"),
        col("month").alias("Month")
    )

    df = df.dropna()

    # Airline code to airline name mapping
    df = df.withColumn(
        "Airline_Name",
        when(col("Airline") == "9E", "Endeavor Air")
        .when(col("Airline") == "AA", "American Airlines")
        .when(col("Airline") == "AS", "Alaska Airlines")
        .when(col("Airline") == "B6", "JetBlue Airways")
        .when(col("Airline") == "DL", "Delta Air Lines")
        .when(col("Airline") == "F9", "Frontier Airlines")
        .when(col("Airline") == "G4", "Allegiant Air")
        .when(col("Airline") == "HA", "Hawaiian Airlines")
        .when(col("Airline") == "MQ", "Envoy Air")
        .when(col("Airline") == "NK", "Spirit Airlines")
        .when(col("Airline") == "OH", "PSA Airlines")
        .when(col("Airline") == "OO", "SkyWest Airlines")
        .when(col("Airline") == "UA", "United Airlines")
        .when(col("Airline") == "WN", "Southwest Airlines")
        .when(col("Airline") == "YX", "Republic Airways")
        .otherwise("Unknown Carrier")
    )

    #Average departure delay by airline

    avg_delay = df.groupBy("Airline", "Airline_Name") \
        .agg(avg("Departure_Delay").alias("Avg_Departure_Delay")) \
        .orderBy("Avg_Departure_Delay")

    avg_delay.show(truncate=False)

    # Cancellation rate by airline

    cancel_rate = df.groupBy("Airline", "Airline_Name") \
        .agg(avg("Cancelled").alias("Cancellation_Rate")) \
        .orderBy("Cancellation_Rate", ascending=False)

    cancel_rate.show(truncate=False)

    # Average departure delay by origin airport

    delay_airports = df.groupBy("Origin_Airport", "Origin_City", "Origin_State") \
        .agg(avg("Departure_Delay").alias("Avg_Delay")) \
        .orderBy("Avg_Delay", ascending=False)

    delay_airports.show(truncate=False)

    # Most common origin airports (by number of flights) --> Busiest airports

    busy_airports = df.groupBy("Origin_Airport", "Origin_City", "Origin_State") \
        .agg(count("*").alias("Flight_Count")) \
        .orderBy("Flight_Count", ascending=False)

    busy_airports.show(truncate=False)

    # Average departure delay by month

    month_delay = df.groupBy("Month") \
        .agg(avg("Departure_Delay").alias("Avg_Delay")) \
        .orderBy("Month")

    month_delay.show()

    # Combine average departure delay and cancellation rate for a comprehensive airline performance benchmark --> Benchmarking airlines based on both delay and cancellation metrics

    benchmark = avg_delay.join(cancel_rate, ["Airline", "Airline_Name"])
    benchmark.show(truncate=False)
        
    # Count of flights with high departure delay (> 60 minutes) by airline

    high_delay = df.filter(col("Departure_Delay") > 60)

    high_delay.groupBy("Airline", "Airline_Name") \
        .count() \
        .orderBy("count", ascending=False) \
        .show(truncate=False)

    # Worst performing airlines (average departure delay and cancellation rate) --> Airlines with the highest average departure delay and cancellation rate are considered the worst performers

    worst = benchmark.orderBy(desc("Avg_Departure_Delay"), desc("Cancellation_Rate"))
    worst.show(truncate=False)

    from pyspark.ml import Pipeline
    from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
    from pyspark.ml.regression import LinearRegression
    from pyspark.ml.classification import LogisticRegression
    from pyspark.ml.evaluation import RegressionEvaluator, BinaryClassificationEvaluator, MulticlassClassificationEvaluator
    
    # ==================== PREPROCESSING ====================
    
    # Create delay classification label
    df = df.withColumn("delay_class", when(df["Departure_Delay"] > 15, 1).otherwise(0))
    
    # Split data
    train, test = df.randomSplit([0.8, 0.2], seed=42)
    
    # ==================== PIPELINE STAGES (REUSABLE) ====================
    
    airline_indexer = StringIndexer(inputCol="Airline", outputCol="airline_idx", handleInvalid="keep")
    airline_encoder = OneHotEncoder(inputCol="airline_idx", outputCol="airline_vec")
    
    origin_indexer = StringIndexer(inputCol="Origin_Airport", outputCol="origin_idx", handleInvalid="keep")
    origin_encoder = OneHotEncoder(inputCol="origin_idx", outputCol="origin_vec")
    
    dest_indexer = StringIndexer(inputCol="Destination_Airport", outputCol="dest_idx", handleInvalid="keep")
    dest_encoder = OneHotEncoder(inputCol="dest_idx", outputCol="dest_vec")
    
    # ==================== TASK 1a: DELAY REGRESSION ====================
    
    assembler_reg = VectorAssembler(
        inputCols=["airline_vec", "origin_vec", "dest_vec", "Month", "Arrival_Delay"],
        outputCol="features_reg",
        handleInvalid="skip"
    )
    
    lr_reg = LinearRegression(featuresCol="features_reg", labelCol="Departure_Delay", maxIter=10)
    
    pipeline_reg = Pipeline(stages=[
        airline_indexer, airline_encoder,
        origin_indexer, origin_encoder,
        dest_indexer, dest_encoder,
        assembler_reg, lr_reg
    ])
    
    model_reg = pipeline_reg.fit(train)
    pred_reg = model_reg.transform(test)
    
    rmse = RegressionEvaluator(labelCol="Departure_Delay", predictionCol="prediction", metricName="rmse").evaluate(pred_reg)
    print(f"Delay Regression RMSE: {rmse:.2f}")
    
    # ==================== TASK 1b: DELAY CLASSIFICATION ====================
    
    assembler_cls = VectorAssembler(
        inputCols=["airline_vec", "origin_vec", "dest_vec", "Month", "Arrival_Delay"],
        outputCol="features_cls",
        handleInvalid="skip"
    )
    
    lr_cls = LogisticRegression(featuresCol="features_cls", labelCol="delay_class", maxIter=10)
    
    pipeline_cls = Pipeline(stages=[
        airline_indexer, airline_encoder,
        origin_indexer, origin_encoder,
        dest_indexer, dest_encoder,
        assembler_cls, lr_cls
    ])
    
    model_cls = pipeline_cls.fit(train)
    pred_cls = model_cls.transform(test)
    
    acc = MulticlassClassificationEvaluator(labelCol="delay_class", predictionCol="prediction", metricName="accuracy").evaluate(pred_cls)
    auc = BinaryClassificationEvaluator(labelCol="delay_class", rawPredictionCol="rawPrediction", metricName="areaUnderROC").evaluate(pred_cls)
    print(f"Delay Classification - Accuracy: {acc:.3f}, AUC: {auc:.3f}")
    
    # ==================== TASK 2: CANCELLATION PREDICTION ====================
    
    # Calculate class weights
    pos_count = train.filter(train["Cancelled"] == 1).count()
    neg_count = train.filter(train["Cancelled"] == 0).count()
    weight_ratio = neg_count / pos_count if pos_count > 0 else 1.0
    
    train_weighted = train.withColumn("weight", when(train["Cancelled"] == 1, weight_ratio).otherwise(1.0))
    
    assembler_cancel = VectorAssembler(
        inputCols=["airline_vec", "origin_vec", "dest_vec", "Month", "Departure_Delay", "Arrival_Delay"],
        outputCol="features_cancel",
        handleInvalid="skip"
    )
    
    lr_cancel = LogisticRegression(featuresCol="features_cancel", labelCol="Cancelled", weightCol="weight", maxIter=10)
    
    pipeline_cancel = Pipeline(stages=[
        airline_indexer, airline_encoder,
        origin_indexer, origin_encoder,
        dest_indexer, dest_encoder,
        assembler_cancel, lr_cancel
    ])
    
    model_cancel = pipeline_cancel.fit(train_weighted)
    pred_cancel = model_cancel.transform(test)
    
    acc_cancel = MulticlassClassificationEvaluator(labelCol="Cancelled", predictionCol="prediction", metricName="accuracy").evaluate(pred_cancel)
    auc_cancel = BinaryClassificationEvaluator(labelCol="Cancelled", rawPredictionCol="rawPrediction", metricName="areaUnderROC").evaluate(pred_cancel)
    print(f"Cancellation Prediction - Accuracy: {acc_cancel:.3f}, AUC: {auc_cancel:.3f}")
        
    spark.stop()