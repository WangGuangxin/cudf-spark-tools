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
import com.nvidia.spark.rapids.tool.profiling.{SkipMergeShuffleEvidence, SqlShuffleSummary}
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
      hasFailedStages: Boolean = false,
      hasFetchFailedOrFdFailure: Boolean = false,
      hasEstimatedMultiBatchMap: Boolean = true,
      maxStageShuffleReadTasks: Int = 200,
      sqlShuffleSummaries: Seq[SqlShuffleSummary] = Seq.empty,
      hasLargeSinglePartitionShuffle: Boolean = false): SkipMergeShuffleEvidence = {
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
      hasFailedStages = hasFailedStages,
      hasFetchFailedOrFdFailure = hasFetchFailedOrFdFailure,
      hasEstimatedMultiBatchMap = hasEstimatedMultiBatchMap,
      maxStageShuffleReadTasks = maxStageShuffleReadTasks,
      sqlShuffleSummaries = sqlShuffleSummaries,
      hasLargeSinglePartitionShuffle = hasLargeSinglePartitionShuffle
    )
  }

  private def healthyInput(
      hasSqlCacheEvidence: Boolean = false,
      applicationHadOom: Boolean = false,
      hasContainerOom: Boolean = false,
      hasShuffleSkew: Boolean = false,
      hostLimitMB: Long = 56L * 1024L,
      effectivePinnedMB: Long = 16L * 1024L,
      taskOverheadMB: Long = 15L,
      executorCores: Int = 8,
      targetExecutors: Int = 2,
      partialFileMemoryThreshold: Double = 0.5,
      shuffleSyncEnabled: Boolean = false,
      evidence: Option[SkipMergeShuffleEvidence] = Some(healthyEvidence()),
      targetBatchSizeBytes: Long = 1L * GiB
  ): SkipMergePolicyInput = {
    SkipMergePolicyInput(
      hasSqlCacheEvidence = hasSqlCacheEvidence,
      applicationHadOom = applicationHadOom,
      hasContainerOom = hasContainerOom,
      hasShuffleSkew = hasShuffleSkew,
      hostLimitMB = hostLimitMB,
      effectivePinnedMB = effectivePinnedMB,
      taskOverheadMB = taskOverheadMB,
      executorCores = executorCores,
      targetExecutors = targetExecutors,
      partialFileMemoryThreshold = partialFileMemoryThreshold,
      shuffleSyncEnabled = shuffleSyncEnabled,
      evidence = evidence,
      targetBatchSizeBytes = targetBatchSizeBytes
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

  test("SkipMergeShufflePolicy models multi-batch handle 2g cliff, skew, and FD pressure") {
    // Unskewed multi-partition map task writing 1600m splits across <=1g batch handles
    val splitAcrossBatches = SkipMergeShufflePolicy.evaluate(
      healthyInput(
        targetBatchSizeBytes = 1L * GiB,
        evidence = Some(healthyEvidence(maxTaskShuffleWriteBytes = 1600L * MiB))))
    splitAcrossBatches.shouldEnable shouldBe true

    // Same 1600m map task with 2g batchSizeBytes can reach 1600m in one handle -> blocked
    val hugeBatchHandle = SkipMergeShufflePolicy.evaluate(
      healthyInput(
        targetBatchSizeBytes = 2L * GiB,
        evidence = Some(healthyEvidence(maxTaskShuffleWriteBytes = 1600L * MiB))))
    hugeBatchHandle.shouldEnable shouldBe false
    hugeBatchHandle.asInstanceOf[SkipMergeDecision.Block].reason should include("2g")

    // Single-partition shuffle merges all batches into one handle -> blocked even at 1g batch
    val singlePartCliff = SkipMergeShufflePolicy.evaluate(
      healthyInput(
        targetBatchSizeBytes = 1L * GiB,
        evidence = Some(healthyEvidence(
          maxTaskShuffleWriteBytes = 1600L * MiB,
          hasLargeSinglePartitionShuffle = true))))
    singlePartCliff.shouldEnable shouldBe false
    singlePartCliff.asInstanceOf[SkipMergeDecision.Block].reason should include("2g")

    // Unknown batchSizeBytes fails closed on large map task
    val unknownBatchCliff = SkipMergeShufflePolicy.evaluate(
      healthyInput(
        targetBatchSizeBytes = 0L,
        evidence = Some(healthyEvidence(maxTaskShuffleWriteBytes = 1600L * MiB))))
    unknownBatchCliff.shouldEnable shouldBe false
    unknownBatchCliff.asInstanceOf[SkipMergeDecision.Block].reason should include("2g")

    // Skewed batches merge into the same partition handle -> blocked even at 1g batchSizeBytes
    val skewDecision = SkipMergeShufflePolicy.evaluate(
      healthyInput(
        hasShuffleSkew = true,
        targetBatchSizeBytes = 1L * GiB,
        evidence = Some(healthyEvidence(maxTaskShuffleWriteBytes = 1100L * MiB))))
    skewDecision.shouldEnable shouldBe false
    skewDecision.asInstanceOf[SkipMergeDecision.Block].reason should include("skew")

    val fdDecision = SkipMergeShufflePolicy.evaluate(
      healthyInput(
        targetExecutors = 2,
        evidence = Some(healthyEvidence(maxSqlShuffleMapTasks = 4500))))
    fdDecision.shouldEnable shouldBe false
    fdDecision.asInstanceOf[SkipMergeDecision.Block].reason should include("file-descriptor")

    // Multi-batch FD amplification: 1200 map tasks x 4 batches (2g / 512m) = 4800 handles
    // -> 2400/executor > 2000 limit, even though mapTasks/executor is only 600.
    val multiBatchFdBlock = SkipMergeShufflePolicy.evaluate(
      healthyInput(
        hostLimitMB = 512L * 1024L,
        effectivePinnedMB = 32L * 1024L,
        targetExecutors = 2,
        targetBatchSizeBytes = 1L * GiB,
        evidence = Some(healthyEvidence(
          maxSqlShuffleWriteBytes = 400L * GiB,
          maxStageShuffleWriteBytes = 200L * GiB,
          maxSqlShuffleMapTasks = 1200,
          maxTaskShuffleWriteBytes = 1400L * MiB,
          sqlShuffleSummaries = Seq(SqlShuffleSummary(
            mapTasks = 1200,
            writeBytes = 400L * GiB,
            largeTaskWriteGroups = Seq((2L * GiB, 1200))))))))
    multiBatchFdBlock.shouldEnable shouldBe false
    multiBatchFdBlock.asInstanceOf[SkipMergeDecision.Block].reason should include("file-descriptor")

    // With 2g batchSizeBytes (1g compressed per batch), each 2g task needs 2 handles -> 1200/exec
    val largerBatchFdOk = SkipMergeShufflePolicy.evaluate(
      healthyInput(
        hostLimitMB = 512L * 1024L,
        effectivePinnedMB = 32L * 1024L,
        targetExecutors = 2,
        targetBatchSizeBytes = 2L * GiB,
        evidence = Some(healthyEvidence(
          maxSqlShuffleWriteBytes = 400L * GiB,
          maxStageShuffleWriteBytes = 200L * GiB,
          maxSqlShuffleMapTasks = 1200,
          maxTaskShuffleWriteBytes = 1400L * MiB,
          sqlShuffleSummaries = Seq(SqlShuffleSummary(
            mapTasks = 1200,
            writeBytes = 400L * GiB,
            largeTaskWriteGroups = Seq((2L * GiB, 1200))))))))
    largerBatchFdOk.shouldEnable shouldBe true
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
    sqlOverrun.asInstanceOf[SkipMergeDecision.Block].reason should include("peak shuffle write")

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

  test("SkipMergeShufflePolicy enforces minimum shuffle benefit") {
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
  }

  test("large shuffle fanout and low write time alone do not block skipMerge") {
    val evidence = healthyEvidence(
      maxTaskShuffleWriteBytes = 600L * MiB,
      maxStageShuffleReadTasks = 600,
      totalShuffleWriteTimeMs = 3000L,
      totalStageRunTimeMs = 100000L)
    Seq(0, 2, 8).foreach { count =>
      val input = healthyInput(targetExecutors = count, evidence = Some(evidence))
      SkipMergeShufflePolicy.evaluate(input).shouldEnable shouldBe true
    }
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

  test("skipMerge uses consecutive submitted stages within each SQL execution") {
    import SkipMergeShuffleEvidence.{peakThreeStageBytes, StageWrite}
    val stages = Seq(
      StageWrite(1, 10, Some(1L), 40L),
      StageWrite(1, 20, Some(4L), 50L),
      StageWrite(1, 30, Some(2L), 0L),
      StageWrite(1, 40, Some(2L), 10L))
    peakThreeStageBytes(stages.reverse) shouldBe 60L
    peakThreeStageBytes(stages.updated(0, stages.head.copy(submitted = None))) shouldBe 90L
    val short = Seq(StageWrite(2, 50, Some(5L), 41L), StageWrite(2, 51, Some(6L), 39L))
    peakThreeStageBytes(stages ++ short) shouldBe 80L
    peakThreeStageBytes(short.take(1)) shouldBe 41L
    peakThreeStageBytes(Seq.empty) shouldBe 0L
    peakThreeStageBytes(short :+ StageWrite(2, 52, None, Long.MaxValue)) shouldBe Long.MaxValue
  }

  test("skipMerge sizing and capacity checks use the same peak window") {
    val ev = healthyEvidence(totalShuffleWriteBytes = 100 * GiB,
      maxSqlShuffleWriteBytes = 100 * GiB, maxStageShuffleWriteBytes = 20 * GiB)
      .copy(peakStageWindowBytes = Some(50 * GiB))
    SkipMergeShufflePolicy.requiredExecutors(ev, 56 * 1024L, 0.5, 1.0) shouldBe Some(2)
    SkipMergeShufflePolicy.evaluate(healthyInput(evidence = Some(ev))).shouldEnable shouldBe true
    SkipMergeShufflePolicy.evaluate(healthyInput(evidence = Some(ev),
      targetExecutors = 1)).shouldEnable shouldBe false
  }

  test("skipMerge falls back to peak SQL writes when window metrics are missing") {
    val ev = healthyEvidence(maxSqlShuffleWriteBytes = 80 * GiB,
      totalShuffleWriteBytes = 240 * GiB)
    def count(bytes: Long, limit: Long = 102400L, ratio: Double = 0.8) =
      SkipMergeShufflePolicy.requiredExecutors(ev.copy(maxSqlShuffleWriteBytes = bytes),
        limit, ratio, 1.0)
    count(1L) shouldBe Some(1)
    count(80 * GiB) shouldBe Some(1)
    count(80 * GiB + 1) shouldBe Some(2)
    count(80 * GiB, ratio = 0.25) shouldBe Some(4)
    count(0L) shouldBe None
    count(GiB, limit = 0L) shouldBe None
    count(GiB, ratio = Double.NaN) shouldBe None
    count(GiB, ratio = 1.1) shouldBe None
  }

  test("QualificationAutoTuner integrates SkipMergeShufflePolicy for SQL cache and evidence") {
    val skipMerge = "spark.rapids.shuffle.multithreaded.skipMerge"
    val connections = "spark.shuffle.io.numConnectionsPerPeer"
    val pinned = "spark.rapids.memory.pinnedPool.size"
    val manager = "spark.shuffle.manager"

    def runQualification(
        hasSqlCache: Boolean = false,
        evidence: Option[SkipMergeShuffleEvidence] = None,
        cacheScan: Boolean = false,
        fallback: Boolean = false,
        pinCount: Boolean = true,
        spillingStages: Set[Long] = Set.empty,
        source: Map[String, String] = Map.empty,
        enforced: Map[String, String] = Map.empty): (Map[String, String], String) = {
      val props = mutable.LinkedHashMap(
        "spark.executor.cores" -> "4",
        "spark.executor.instances" -> "84",
        "spark.executor.memory" -> "16g",
        "spark.sql.files.maxPartitionBytes" -> "128m",
        "spark.sql.shuffle.partitions" -> "200")
      if (!pinCount) props("spark.adb.version") = "3.5.1"
      props ++= source
      val info = getMockInfoProvider(
        0.0, Seq(0L), Seq(0.0), props, Some("3.5.1"),
        shuffleStagesWithPosSpilling = spillingStages,
        hasSqlCache = hasSqlCache || cacheScan,
        hasInMemoryTableScan = cacheScan,
        hasFallbackForHeapSizing = fallback,
        largestCpuShuffleReadStage = Some((1032L, 74L * GiB)),
        skipMergeShuffleEvidence = evidence)
      // Keep the original memory pressure for fixed-size tests. For automatic sizing use
      // the ADB .8 worker with a 24 GiB heap cap and the Q5 CPU shuffle measurements.
      val instances = if (pinCount) {
        Map("spark.executor.instances" -> "2", "spark.executor.memory" -> "64g")
      } else {
        Map("spark.rapids.memory.pinnedPool.size" -> "16g")
      }
      val baseEnforced = Map(
        "spark.rapids.memory.host.offHeapLimit.enabled" -> "true") ++ instances ++ enforced
      val target = ToolTestUtils.buildTargetClusterInfo(
        cpuCores = Some(32),
        memoryGB = Some(if (pinCount) 128L else 188L),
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

    val q5 = Some(healthyEvidence(maxSqlShuffleWriteBytes = 135878233538L,
      totalShuffleWriteBytes = 135878233538L, maxStageShuffleWriteBytes = 81370514976L))
    val codec = "spark.io.compression.codec"
    val level = "spark.io.compression.zstd.level"
    val threshold = "spark.rapids.memory.host.partialFileBufferMemoryThreshold"
    val instanceKey = "spark.executor.instances"
    // Q1 fits the host budget with 15 executors, even with spill in CPU shuffle stages.
    val q1 = healthyEvidence(totalShuffleWriteBytes = 2111555662956L,
      maxSqlShuffleWriteBytes = 2111555662956L, maxStageShuffleWriteBytes = 996L * GiB,
      maxTaskShuffleWriteBytes = 730L * MiB, maxStageShuffleReadTasks = 1440,
      totalShuffleWriteTimeMs = 78020994L, totalStageRunTimeMs = 1158027187L)
      .copy(peakStageWindowBytes = Some(2083042783650L))
    Seq(Set.empty[Long], Set(6L, 7L, 8L)).foreach { stages =>
      val (recs, comments) = runQualification(evidence = Some(q1), pinCount = false,
        fallback = true, spillingStages = stages)
      withClue(comments) { recs.get(skipMerge) shouldBe Some("true") }
      recs(instanceKey) shouldBe "15"
    }

    val (sized, reasons) = runQualification(evidence = q5, pinCount = false)
    withClue(reasons) { sized.get(skipMerge) shouldBe Some("true") }
    sized("spark.executor.memory") shouldBe "24g"
    sized(instanceKey) shouldBe "1"
    sized(threshold) shouldBe "0.8"
    sized(codec) shouldBe "zstd"
    sized(level) shouldBe "3"
    val (lz4, _) = runQualification(evidence = q5, pinCount = false,
      source = Map(codec -> "lz4"), enforced = Map(threshold -> "0.4"))
    lz4(codec) shouldBe "zstd"
    lz4(instanceKey) shouldBe "2"
    val (zstd, _) = runQualification(evidence = q5, pinCount = false,
      source = Map(codec -> "zstd", level -> "3"))
    zstd(instanceKey) shouldBe "2"
    val (uncompressed, _) = runQualification(evidence = q5, pinCount = false,
      source = Map("spark.shuffle.compress" -> "false"))
    uncompressed(instanceKey) shouldBe "2"
    uncompressed.get(codec) shouldBe None
    val (snappy, _) = runQualification(evidence = q5, pinCount = false,
      source = Map(codec -> "snappy"))
    snappy.get(codec) should not be Some("zstd")
    snappy.get(level) shouldBe None
    snappy(instanceKey) shouldBe "2"
    val (disabled, _) = runQualification(evidence = q5, pinCount = false,
      enforced = Map(skipMerge -> "false"))
    disabled.get(codec) shouldBe None
    disabled.get(threshold) shouldBe None
    val (unsafe, _) = runQualification(hasSqlCache = true, evidence = q5, pinCount = false)
    unsafe.get(skipMerge) shouldBe None
    unsafe.get(codec) shouldBe None
    unsafe.get(instanceKey) shouldBe disabled.get(instanceKey)

    // The 3.5.1 cache scan is CPU by default, but the downstream SQL shuffle can use skipMerge.
    val cached = runQualification(cacheScan = true, evidence = q5, pinCount = false)._1
    cached("spark.executor.memory") shouldBe "64g"
    cached(skipMerge) shouldBe "true"
    cached(instanceKey) shouldBe "1"
    cached(codec) shouldBe "zstd"
    cached.get(AutoTuner.IN_MEMORY_TABLE_SCAN_PROPERTY) shouldBe None
    runQualification(cacheScan = true)._1.get(skipMerge) shouldBe None
    val failed = Some(healthyEvidence(hasFailedStages = true))
    runQualification(cacheScan = true, evidence = failed)._1.get(skipMerge) shouldBe None
    val fallback = runQualification(fallback = true, evidence = q5, pinCount = false)._1
    fallback("spark.executor.memory") shouldBe "64g"

    // 1. Unverified SQL cache usage still blocks skipMerge.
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
      source = Map(codec -> "zstd"),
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

    // 5. Pipeline ordering: skipMerge observes recommended/enforced batchSizeBytes
    val largeUnskewedEvidence = Some(healthyEvidence(maxTaskShuffleWriteBytes = 1600L * MiB))
    val (defaultBatchRecs, _) = runQualification(evidence = largeUnskewedEvidence)
    defaultBatchRecs(skipMerge) shouldBe "true"
    val (largeBatchRecs, largeBatchComments) = runQualification(
      evidence = largeUnskewedEvidence,
      enforced = Map("spark.rapids.sql.batchSizeBytes" -> "2g"))
    largeBatchRecs.get(skipMerge) shouldBe None
    largeBatchComments should include("2g partial-file host buffer limit")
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
    okEvidence.peakStageWindowBytes.get should be > 0L
    okEvidence.shuffleSizingBytes should be <= okEvidence.maxSqlShuffleWriteBytes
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
