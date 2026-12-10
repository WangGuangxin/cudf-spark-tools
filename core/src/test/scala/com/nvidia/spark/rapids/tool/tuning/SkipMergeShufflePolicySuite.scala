/*
 * Copyright (c) 2026, NVIDIA CORPORATION.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.nvidia.spark.rapids.tool.tuning

import java.nio.charset.StandardCharsets
import java.nio.file.Files

import scala.collection.mutable

import com.nvidia.spark.rapids.{ShuffleDiskSavingsSummary, SparkRapidsShuffleDiskSavingsEvent}
import com.nvidia.spark.rapids.tool.{EventLogPathProcessor, GpuTypes, PlatformFactory, PlatformNames, ToolTestUtils}
import com.nvidia.spark.rapids.tool.analysis.AppSparkMetricsAnalyzer
import com.nvidia.spark.rapids.tool.profiling.SkipMergeShuffleEvidence
import com.nvidia.spark.rapids.tool.qualification.PluginTypeChecker
import com.nvidia.spark.rapids.tool.tuning.config.{QualTuningConfigProvider, TuningConfigEntry, TuningConfigProvider}
import org.apache.hadoop.conf.Configuration
import org.scalatest.matchers.should.Matchers._

import org.apache.spark.sql.TrampolineUtil
import org.apache.spark.sql.rapids.tool.profiling.ApplicationInfo
import org.apache.spark.sql.rapids.tool.qualification.QualificationAppInfo
import org.apache.spark.sql.rapids.tool.util.EventUtils

class SkipMergeShufflePolicySuite extends BaseAutoTunerSuite {
  override val autoTunerHelper: AutoTunerHelper = QualificationAutoTunerHelper

  private val MiB: Long = 1024L * 1024L
  private val GiB: Long = 1024L * MiB

  private def healthyEvidence(
      totalShuffleWriteBytes: Long = 8L * GiB,
      totalShuffleReadBytes: Long = 8L * GiB,
      nonSqlShuffleWriteBytes: Long = 0L,
      maxSqlShuffleWriteBytes: Long = 8L * GiB,
      maxSqlAllocatedFootprintBytes: Long = 10L * GiB,
      maxSqlShuffleMapTasks: Int = 200,
      maxStageShuffleWriteBytes: Long = 4L * GiB,
      maxStageShuffleReadBytes: Long = 4L * GiB,
      maxTaskShuffleWriteBytes: Long = 128L * MiB,
      smallMapTaskCount: Int = 0,
      totalShuffleMapTaskCount: Int = 200,
      totalShuffleWriteTimeMs: Long = 15000L,
      totalShuffleReadFetchWaitTimeMs: Long = 5000L,
      totalStageRunTimeMs: Long = 100000L,
      maxRemoteReadRatio: Double = 0.5,
      hasFailedStages: Boolean = false,
      hasFetchFailedOrFdFailure: Boolean = false,
      hasEstimatedMultiBatchMap: Boolean = true,
      maxStageShuffleReadTasks: Int = 200,
      hasLargeHighFanoutRemoteStage: Boolean = false): SkipMergeShuffleEvidence = {
    SkipMergeShuffleEvidence(
      totalShuffleWriteBytes = totalShuffleWriteBytes,
      totalShuffleReadBytes = totalShuffleReadBytes,
      nonSqlShuffleWriteBytes = nonSqlShuffleWriteBytes,
      maxSqlShuffleWriteBytes = maxSqlShuffleWriteBytes,
      maxSqlAllocatedFootprintBytes = maxSqlAllocatedFootprintBytes,
      maxSqlShuffleMapTasks = maxSqlShuffleMapTasks,
      maxStageShuffleWriteBytes = maxStageShuffleWriteBytes,
      maxStageShuffleReadBytes = maxStageShuffleReadBytes,
      maxTaskShuffleWriteBytes = maxTaskShuffleWriteBytes,
      smallMapTaskCount = smallMapTaskCount,
      totalShuffleMapTaskCount = totalShuffleMapTaskCount,
      totalShuffleWriteTimeMs = totalShuffleWriteTimeMs,
      totalShuffleReadFetchWaitTimeMs = totalShuffleReadFetchWaitTimeMs,
      totalStageRunTimeMs = totalStageRunTimeMs,
      maxRemoteReadRatio = maxRemoteReadRatio,
      hasFailedStages = hasFailedStages,
      hasFetchFailedOrFdFailure = hasFetchFailedOrFdFailure,
      hasEstimatedMultiBatchMap = hasEstimatedMultiBatchMap,
      maxStageShuffleReadTasks = maxStageShuffleReadTasks,
      hasLargeHighFanoutRemoteStage = hasLargeHighFanoutRemoteStage
    )
  }

  private def healthyInput(
      hasSqlCacheEvidence: Boolean = false,
      applicationHadOom: Boolean = false,
      hasContainerOom: Boolean = false,
      hasShuffleStageSpill: Boolean = false,
      hasShuffleSkew: Boolean = false,
      hostLimitMB: Long = 56L * 1024L,
      effectivePinnedMB: Long = 16L * 1024L,
      taskOverheadMB: Long = 15L,
      executorCores: Int = 8,
      targetExecutors: Int = 2,
      partialFileMemoryThreshold: Double = 0.5,
      shuffleSyncEnabled: Boolean = false,
      evidence: Option[SkipMergeShuffleEvidence] = Some(healthyEvidence())
  ): SkipMergePolicyInput = {
    SkipMergePolicyInput(
      hasSqlCacheEvidence = hasSqlCacheEvidence,
      applicationHadOom = applicationHadOom,
      hasContainerOom = hasContainerOom,
      hasShuffleStageSpill = hasShuffleStageSpill,
      hasShuffleSkew = hasShuffleSkew,
      hostLimitMB = hostLimitMB,
      effectivePinnedMB = effectivePinnedMB,
      taskOverheadMB = taskOverheadMB,
      executorCores = executorCores,
      targetExecutors = targetExecutors,
      partialFileMemoryThreshold = partialFileMemoryThreshold,
      shuffleSyncEnabled = shuffleSyncEnabled,
      evidence = evidence
    )
  }

  test("SparkRapidsShuffleDiskSavingsEvent deserializes from event log JSON and summarizes") {
    val line1 =
      """{"Event":"com.nvidia.spark.rapids.SparkRapidsShuffleDiskSavingsEvent",""" +
        """"shuffleId":3,"bytesFromMemory":104857600,"bytesFromDisk":26214400,""" +
        """"numExpansions":2,"numSpills":1,"numForcedFileOnly":0}"""
    val line2 =
      """{"Event":"com.nvidia.spark.rapids.SparkRapidsShuffleDiskSavingsEvent",""" +
        """"shuffleId":7,"bytesFromMemory":209715200,"bytesFromDisk":0,""" +
        """"numExpansions":1,"numSpills":0,"numForcedFileOnly":0}"""

    val e1 = EventUtils.getEventFromJsonMethod(line1).get
    val e2 = EventUtils.getEventFromJsonMethod(line2).get

    e1 shouldBe SparkRapidsShuffleDiskSavingsEvent(
      shuffleId = 3,
      bytesFromMemory = 104857600L,
      bytesFromDisk = 26214400L,
      numExpansions = 2,
      numSpills = 1,
      numForcedFileOnly = 0)
    e2 shouldBe SparkRapidsShuffleDiskSavingsEvent(
      shuffleId = 7,
      bytesFromMemory = 209715200L,
      bytesFromDisk = 0L,
      numExpansions = 1,
      numSpills = 0,
      numForcedFileOnly = 0)

    val summary = ShuffleDiskSavingsSummary.fromEvents(Seq(
      e1.asInstanceOf[SparkRapidsShuffleDiskSavingsEvent],
      e2.asInstanceOf[SparkRapidsShuffleDiskSavingsEvent])).get
    summary.eventCount shouldBe 2
    summary.distinctShuffleCount shouldBe 2
    summary.bytesFromMemory shouldBe 314572800L
    summary.bytesFromDisk shouldBe 26214400L
    summary.numExpansions shouldBe 3L
    summary.numSpills shouldBe 1L
    summary.numForcedFileOnly shouldBe 0L
    summary.memoryHitRatio shouldBe (314572800.0 / (314572800.0 + 26214400.0) +- 1e-6)
  }

  test("SkipMergeShufflePolicy enables healthy memory-resident SQL shuffle") {
    val decision = SkipMergeShufflePolicy.evaluate(healthyInput())
    decision shouldBe a[SkipMergeDecision.Enable]
    decision.shouldEnable shouldBe true
    decision.asInstanceOf[SkipMergeDecision.Enable].benefitSignals should not be empty
  }

  test("SkipMergeShufflePolicy blocks SQL cache, OOM, failed stages, and RDD shuffles") {
    val cacheDecision = SkipMergeShufflePolicy.evaluate(healthyInput(hasSqlCacheEvidence = true))
    cacheDecision shouldBe a[SkipMergeDecision.Block]
    cacheDecision.asInstanceOf[SkipMergeDecision.Block].isStabilityRisk shouldBe true
    cacheDecision.asInstanceOf[SkipMergeDecision.Block].reason should include("SQL cache")

    val oomDecision = SkipMergeShufflePolicy.evaluate(healthyInput(applicationHadOom = true))
    oomDecision.shouldEnable shouldBe false
    oomDecision.asInstanceOf[SkipMergeDecision.Block].reason should include("OOM")

    val failedStageDecision = SkipMergeShufflePolicy.evaluate(
      healthyInput(evidence = Some(healthyEvidence(hasFailedStages = true))))
    failedStageDecision.shouldEnable shouldBe false
    failedStageDecision.asInstanceOf[SkipMergeDecision.Block].reason should include("failed stages")

    val fetchFailedDecision = SkipMergeShufflePolicy.evaluate(
      healthyInput(evidence = Some(healthyEvidence(hasFetchFailedOrFdFailure = true))))
    fetchFailedDecision.shouldEnable shouldBe false
    fetchFailedDecision.asInstanceOf[SkipMergeDecision.Block].reason should include("FetchFailed")

    val rddDecision = SkipMergeShufflePolicy.evaluate(
      healthyInput(evidence = Some(healthyEvidence(
        totalShuffleWriteBytes = 10L * GiB,
        nonSqlShuffleWriteBytes = 3L * GiB))))
    rddDecision.shouldEnable shouldBe false
    rddDecision.asInstanceOf[SkipMergeDecision.Block].reason should include("Non-SQL")
  }

  test("SkipMergeShufflePolicy blocks 2g single-task cliff, skew, and FD pressure") {
    val hugeTaskDecision = SkipMergeShufflePolicy.evaluate(
      healthyInput(evidence = Some(healthyEvidence(maxTaskShuffleWriteBytes = 1600L * MiB))))
    hugeTaskDecision.shouldEnable shouldBe false
    hugeTaskDecision.asInstanceOf[SkipMergeDecision.Block].reason should include("2g")

    val skewDecision = SkipMergeShufflePolicy.evaluate(
      healthyInput(
        hasShuffleSkew = true,
        evidence = Some(healthyEvidence(maxTaskShuffleWriteBytes = 1100L * MiB))))
    skewDecision.shouldEnable shouldBe false
    skewDecision.asInstanceOf[SkipMergeDecision.Block].reason should include("skew")

    val fdDecision = SkipMergeShufflePolicy.evaluate(
      healthyInput(
        targetExecutors = 2,
        evidence = Some(healthyEvidence(maxSqlShuffleMapTasks = 4500))))
    fdDecision.shouldEnable shouldBe false
    fdDecision.asInstanceOf[SkipMergeDecision.Block].reason should include("file-descriptor")
  }

  test("SkipMergeShufflePolicy blocks SQL memory overrun and small-map amplification") {
    // hostLimit = 56g, threshold = 0.5 => effectiveShuffleBudget = 28g/executor
    val sqlOverrun = SkipMergeShufflePolicy.evaluate(
      healthyInput(
        hostLimitMB = 56L * 1024L,
        effectivePinnedMB = 16L * 1024L,
        targetExecutors = 2,
        evidence = Some(healthyEvidence(
          maxSqlShuffleWriteBytes = 60L * GiB,
          maxStageShuffleWriteBytes = 20L * GiB))))
    sqlOverrun.shouldEnable shouldBe false
    sqlOverrun.asInstanceOf[SkipMergeDecision.Block].reason should include("cumulative SQL")

    // With CPU shuffle spill, effective budget tightens by 0.7x (28g * 0.7 = 19.6g)
    val spillOverrun = SkipMergeShufflePolicy.evaluate(
      healthyInput(
        hasShuffleStageSpill = true,
        hostLimitMB = 56L * 1024L,
        effectivePinnedMB = 16L * 1024L,
        targetExecutors = 2,
        evidence = Some(healthyEvidence(
          maxSqlShuffleWriteBytes = 44L * GiB,
          maxStageShuffleWriteBytes = 20L * GiB))))
    spillOverrun.shouldEnable shouldBe false

    // Many tiny map tasks (< 4 MiB) inflating 32 MiB initial buffers beyond 70% of budget
    val smallMapOverrun = SkipMergeShufflePolicy.evaluate(
      healthyInput(
        hostLimitMB = 20L * 1024L,
        effectivePinnedMB = 4L * 1024L,
        targetExecutors = 2,
        evidence = Some(healthyEvidence(
          totalShuffleWriteBytes = 2L * GiB,
          maxSqlShuffleWriteBytes = 2L * GiB,
          maxStageShuffleWriteBytes = 2L * GiB,
          maxSqlAllocatedFootprintBytes = 18L * GiB,
          smallMapTaskCount = 500,
          totalShuffleMapTaskCount = 550,
          maxSqlShuffleMapTasks = 550))))
    smallMapOverrun.shouldEnable shouldBe false
    smallMapOverrun.asInstanceOf[SkipMergeDecision.Block].reason should include("amplification")
  }

  test("SkipMergeShufflePolicy enforces performance benefit gates and high-fanout risk") {
    val noShuffle = SkipMergeShufflePolicy.evaluate(
      healthyInput(evidence = Some(healthyEvidence(totalShuffleWriteBytes = 0L))))
    noShuffle.shouldEnable shouldBe false
    noShuffle.asInstanceOf[SkipMergeDecision.Block].isStabilityRisk shouldBe false

    val tinyShuffle = SkipMergeShufflePolicy.evaluate(
      healthyInput(evidence = Some(healthyEvidence(
        totalShuffleWriteBytes = 64L * MiB,
        maxSqlShuffleWriteBytes = 64L * MiB,
        maxStageShuffleWriteBytes = 64L * MiB,
        maxSqlAllocatedFootprintBytes = 128L * MiB,
        totalShuffleWriteTimeMs = 100L,
        totalShuffleReadFetchWaitTimeMs = 50L,
        totalStageRunTimeMs = 100000L))))
    tinyShuffle.shouldEnable shouldBe false
    tinyShuffle.asInstanceOf[SkipMergeDecision.Block].reason should include("too small")

    // Same tiny volume passes when spark.shuffle.sync=true
    val syncShuffle = SkipMergeShufflePolicy.evaluate(
      healthyInput(
        shuffleSyncEnabled = true,
        evidence = Some(healthyEvidence(
          totalShuffleWriteBytes = 20L * MiB,
          maxSqlShuffleWriteBytes = 20L * MiB,
          maxStageShuffleWriteBytes = 20L * MiB,
          maxSqlAllocatedFootprintBytes = 64L * MiB,
          totalShuffleWriteTimeMs = 100L,
          totalShuffleReadFetchWaitTimeMs = 50L,
          totalStageRunTimeMs = 100000L))))
    syncShuffle.shouldEnable shouldBe true

    // Tiny shuffle volume (< 16m/exec) is blocked even if CPU shuffle time ratio >= 5%
    val tinyHighTimeRatio = SkipMergeShufflePolicy.evaluate(
      healthyInput(evidence = Some(healthyEvidence(
        totalShuffleWriteBytes = 8L * MiB,
        maxSqlShuffleWriteBytes = 8L * MiB,
        maxStageShuffleWriteBytes = 8L * MiB,
        maxSqlAllocatedFootprintBytes = 64L * MiB,
        smallMapTaskCount = 2,
        totalShuffleMapTaskCount = 2,
        maxSqlShuffleMapTasks = 2,
        totalShuffleWriteTimeMs = 7000L,
        totalShuffleReadFetchWaitTimeMs = 1000L,
        totalStageRunTimeMs = 100000L))))
    tinyHighTimeRatio.shouldEnable shouldBe false
    tinyHighTimeRatio.asInstanceOf[SkipMergeDecision.Block].reason should include("floor")

    // High-fanout remote read from large map with low write-time share is blocked
    val highFanout = SkipMergeShufflePolicy.evaluate(
      healthyInput(evidence = Some(healthyEvidence(
        hasLargeHighFanoutRemoteStage = true,
        totalShuffleWriteTimeMs = 3000L,
        totalStageRunTimeMs = 100000L))))
    highFanout.shouldEnable shouldBe false
    highFanout.asInstanceOf[SkipMergeDecision.Block].reason should include("High-fanout")
  }

  test("SkipMergePolicyConfig loads defaults and user overrides from TuningConfigProvider") {
    val defaultProvider = TuningConfigProvider.builder.build[QualTuningConfigProvider]
    val defaults = SkipMergePolicyConfig.fromProvider(defaultProvider)
    defaults shouldBe SkipMergePolicyConfig.default

    val customConfigs = ToolTestUtils.buildTuningConfigs(default = List(
      TuningConfigEntry(
        name = SkipMergePolicyConfig.MIN_SHUFFLE_PER_EXECUTOR_KEY, default = "256m"),
      TuningConfigEntry(
        name = SkipMergePolicyConfig.MAX_PARTIAL_FILES_PER_EXECUTOR_KEY, default = "1500")))
    val customProvider = TuningConfigProvider.builder
      .withUserProvidedConfig(Some(customConfigs))
      .build[QualTuningConfigProvider]
    val custom = SkipMergePolicyConfig.fromProvider(customProvider)
    custom.minShufflePerExecutorBytes shouldBe 256L * MiB
    custom.maxPartialFilesPerExecutor shouldBe 1500
  }

  test("QualificationAutoTuner integrates SkipMergeShufflePolicy for SQL cache and evidence") {
    val skipMerge = "spark.rapids.shuffle.multithreaded.skipMerge"
    val connections = "spark.shuffle.io.numConnectionsPerPeer"
    val pinned = "spark.rapids.memory.pinnedPool.size"
    val manager = "spark.shuffle.manager"

    def runQualification(
        hasSqlCache: Boolean = false,
        evidence: Option[SkipMergeShuffleEvidence] = None,
        enforced: Map[String, String] = Map.empty): (Map[String, String], String) = {
      val props = mutable.LinkedHashMap(
        "spark.executor.cores" -> "4",
        "spark.executor.instances" -> "84",
        "spark.executor.memory" -> "16g",
        "spark.sql.files.maxPartitionBytes" -> "128m",
        "spark.sql.shuffle.partitions" -> "200")
      val info = getMockInfoProvider(
        0.0, Seq(0L), Seq(0.0), props, Some("3.5.1"),
        hasSqlCache = hasSqlCache,
        largestCpuShuffleReadStage = Some((1032L, 74L * GiB)),
        skipMergeShuffleEvidence = evidence)
      val baseEnforced = Map(
        "spark.executor.instances" -> "2",
        "spark.rapids.memory.host.offHeapLimit.enabled" -> "true") ++ enforced
      val target = ToolTestUtils.buildTargetClusterInfo(
        cpuCores = Some(32),
        memoryGB = Some(128L),
        gpuCount = Some(1),
        gpuDevice = Some(GpuTypes.L4.toString),
        enforcedSparkProperties = baseEnforced)
      val platform = PlatformFactory.createInstance(PlatformNames.ONPREM, Some(target))
      configureEventLogClusterInfoForTest(
        platform, numCores = 4, numWorkers = 1, gpuCount = 1, sparkProperties = props.toMap)
      val tuningConfigs = ToolTestUtils.buildTuningConfigs(qualification = List(
        TuningConfigEntry(name = "HEAP_PER_CORE", default = "2g")))
      val (recs, comments) = buildAutoTunerForTests(
        info, platform, userProvidedTuningConfigs = Some(tuningConfigs))
        .getRecommendedProperties(showOnlyUpdatedProps = false)
      (recs.map(p => p.name -> p.getTuneValue()).toMap, comments.map(_.comment).mkString("\n"))
    }

    // 1. SQL cache forbids skipMerge and cascades cleanly (no pinned reduction, no 4 connections)
    val (cacheRecs, cacheComments) = runQualification(hasSqlCache = true)
    cacheRecs.get(skipMerge) shouldBe None
    cacheRecs.get(connections) shouldBe None
    cacheRecs.get(manager) shouldBe None
    cacheRecs(pinned) shouldBe "32g"
    cacheComments should include("SQL cache")

    // 2. Healthy CPU evidence enables skipMerge + connections + RapidsShuffleManager
    val (goodRecs, _) = runQualification(evidence = Some(healthyEvidence()))
    goodRecs(skipMerge) shouldBe "true"
    goodRecs(connections) shouldBe "4"
    goodRecs(manager) shouldBe "com.nvidia.spark.rapids.spark351.RapidsShuffleManager"

    // 3. Over-budget CPU evidence blocks skipMerge with explanation
    val (overRecs, overComments) = runQualification(
      evidence = Some(healthyEvidence(
        maxSqlShuffleWriteBytes = 80L * GiB,
        maxStageShuffleWriteBytes = 40L * GiB)))
    overRecs.get(skipMerge) shouldBe None
    overRecs.get(connections) shouldBe None
    overComments should include("is not recommended")

    // 4. User-enforced skipMerge=true with SQL cache warns without overriding
    val (enforcedRecs, enforcedComments) = runQualification(
      hasSqlCache = true,
      enforced = Map(skipMerge -> "true"))
    enforcedRecs(skipMerge) shouldBe "true"
    enforcedComments should include("heuristic checks flagged a risk")
  }

  test("EventProcessorBase records SparkRapidsShuffleDiskSavingsEvent into AppBase") {
    TrampolineUtil.withTempDir { dir =>
      val logFile = dir.toPath.resolve("disk-savings-eventlog")
      val lines = Seq(
        """{"Event":"SparkListenerLogStart","Spark Version":"3.5.7"}""",
        """{"Event":"SparkListenerApplicationStart","App Name":"test",""" +
          """"App ID":"app-disk-savings-1","Timestamp":1700000000000,"User":"test"}""",
        """{"Event":"com.nvidia.spark.rapids.SparkRapidsShuffleDiskSavingsEvent",""" +
          """"shuffleId":1,"bytesFromMemory":52428800,"bytesFromDisk":10485760,""" +
          """"numExpansions":2,"numSpills":1,"numForcedFileOnly":0}""",
        """{"Event":"com.nvidia.spark.rapids.SparkRapidsShuffleDiskSavingsEvent",""" +
          """"shuffleId":2,"bytesFromMemory":104857600,"bytesFromDisk":0,""" +
          """"numExpansions":0,"numSpills":0,"numForcedFileOnly":0}""",
        """{"Event":"SparkListenerApplicationEnd","Timestamp":1700000010000}"""
      )
      Files.write(logFile, lines.mkString("\n").getBytes(StandardCharsets.UTF_8))

      val hadoopConf = new Configuration()
      val eventLogInfo = EventLogPathProcessor
        .getEventLogInfo(logFile.toString, hadoopConf).head._1
      val app = new ApplicationInfo(hadoopConf, eventLogInfo)
      app.shuffleDiskSavingsEvents.size shouldBe 2
      val summary = app.getShuffleDiskSavingsSummary.get
      summary.distinctShuffleCount shouldBe 2
      summary.bytesFromMemory shouldBe 157286400L
      summary.bytesFromDisk shouldBe 10485760L
      summary.numExpansions shouldBe 2L
      summary.numSpills shouldBe 1L
      summary.numForcedFileOnly shouldBe 0L
    }
  }

  test("SkipMergeShuffleEvidence extracts real CPU shuffle metrics from Qualification logs") {
    val hadoopConf = new Configuration()
    val qualDir = ToolTestUtils.getTestResourcePath("spark-events-qualification")
    val platform = PlatformFactory.createInstance(PlatformNames.ONPREM)

    def extractEvidence(fileName: String): SkipMergeShuffleEvidence = {
      val eventLogInfo = EventLogPathProcessor
        .getEventLogInfo(s"$qualDir/$fileName", hadoopConf).head._1
      val app = QualificationAppInfo.createApp(
        eventLogInfo, hadoopConf, new PluginTypeChecker(),
        reportSqlLevel = true, mlOpsEnabled = false, penalizeTransitions = false,
        platform = platform).right.get
      val stageAggs = AppSparkMetricsAnalyzer(app).aggregateSparkMetricsByStage(1)
      SkipMergeShuffleEvidence.fromQualificationApp(app, stageAggs).get
    }

    val okEvidence = extractEvidence("nds_q86_test")
    okEvidence.hasFailedStages shouldBe false
    okEvidence.totalShuffleWriteBytes should be > 0L
    okEvidence.maxSqlShuffleWriteBytes should be > 0L
    okEvidence.maxSqlShuffleMapTasks should be > 0

    // Synthetic event log with a FetchFailed stage failure is detected and blocks skipMerge
    TrampolineUtil.withTempDir { dir =>
      val failedLog = dir.toPath.resolve("fetch-failed-eventlog")
      val lines = Seq(
        """{"Event":"SparkListenerLogStart","Spark Version":"3.5.7"}""",
        """{"Event":"SparkListenerApplicationStart","App Name":"fail-test",""" +
          """"App ID":"app-fail-1","Timestamp":1700000000000,"User":"test"}""",
        """{"Event":"SparkListenerStageSubmitted","Stage Info":{"Stage ID":0,""" +
          """"Stage Attempt ID":0,"Stage Name":"shuffle","Number of Tasks":4,""" +
          """"RDD Info":[],"Parent IDs":[],"Details":"","Accumulables":[]}}""",
        """{"Event":"SparkListenerStageCompleted","Stage Info":{"Stage ID":0,""" +
          """"Stage Attempt ID":0,"Stage Name":"shuffle","Number of Tasks":4,""" +
          """"RDD Info":[],"Parent IDs":[],"Details":"","Submission Time":1700000001000,""" +
          """"Completion Time":1700000002000,"Failure Reason":"FetchFailed(null,0,0,0,err)",""" +
          """"Accumulables":[]}}""",
        """{"Event":"SparkListenerApplicationEnd","Timestamp":1700000010000}"""
      )
      Files.write(failedLog, lines.mkString("\n").getBytes(StandardCharsets.UTF_8))
      val failedEventLogInfo = EventLogPathProcessor
        .getEventLogInfo(failedLog.toString, hadoopConf).head._1
      val failedApp = QualificationAppInfo.createApp(
        failedEventLogInfo, hadoopConf, new PluginTypeChecker(),
        reportSqlLevel = true, mlOpsEnabled = false, penalizeTransitions = false,
        platform = platform).right.get
      val failStageAggs = AppSparkMetricsAnalyzer(failedApp).aggregateSparkMetricsByStage(1)
      val failEvidence = SkipMergeShuffleEvidence
        .fromQualificationApp(failedApp, failStageAggs).get
      failEvidence.hasFailedStages shouldBe true
      failEvidence.hasFetchFailedOrFdFailure shouldBe true
      SkipMergeShufflePolicy.evaluate(healthyInput(evidence = Some(failEvidence)))
        .shouldEnable shouldBe false
    }
  }
}
