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

import scala.collection.mutable.ArrayBuffer
import scala.util.Try

import com.nvidia.spark.rapids.tool.profiling.SkipMergeShuffleEvidence
import com.nvidia.spark.rapids.tool.tuning.config.TuningConfigProvider

import org.apache.spark.network.util.ByteUnit
import org.apache.spark.sql.rapids.tool.util.StringUtils

/**
 * Configurable thresholds for the skipMerge Qualification heuristic policy.
 */
case class SkipMergePolicyConfig(
    cpuToGpuSizeFactor: Double,
    maxNonSqlShuffleRatio: Double,
    maxSingleTaskWriteBytes: Long,
    maxSkewTaskWriteBytes: Long,
    maxPartialFilesPerExecutor: Int,
    maxSqlToBudgetRatio: Double,
    minShufflePerExecutorBytes: Long,
    minShuffleTimeRatio: Double,
    maxSmallMapTaskRatio: Double)

object SkipMergePolicyConfig {
  val CPU_TO_GPU_SIZE_FACTOR_KEY = "SKIP_MERGE_CPU_TO_GPU_SIZE_FACTOR"
  val MAX_NON_SQL_SHUFFLE_RATIO_KEY = "SKIP_MERGE_MAX_NON_SQL_SHUFFLE_RATIO"
  val MAX_SINGLE_TASK_WRITE_KEY = "SKIP_MERGE_MAX_SINGLE_TASK_WRITE_BYTES"
  val MAX_SKEW_TASK_WRITE_KEY = "SKIP_MERGE_MAX_SKEW_TASK_WRITE_BYTES"
  val MAX_PARTIAL_FILES_PER_EXECUTOR_KEY = "SKIP_MERGE_MAX_PARTIAL_FILES_PER_EXECUTOR"
  val MAX_SQL_TO_BUDGET_RATIO_KEY = "SKIP_MERGE_MAX_SQL_TO_BUDGET_RATIO"
  val MIN_SHUFFLE_PER_EXECUTOR_KEY = "SKIP_MERGE_MIN_SHUFFLE_PER_EXECUTOR"
  val MIN_SHUFFLE_TIME_RATIO_KEY = "SKIP_MERGE_MIN_SHUFFLE_TIME_RATIO"
  val MAX_SMALL_MAP_TASK_RATIO_KEY = "SKIP_MERGE_MAX_SMALL_MAP_TASK_RATIO"

  val default: SkipMergePolicyConfig = SkipMergePolicyConfig(
    cpuToGpuSizeFactor = 1.0,
    maxNonSqlShuffleRatio = 0.2,
    maxSingleTaskWriteBytes = 1536L * 1024L * 1024L,
    maxSkewTaskWriteBytes = 1024L * 1024L * 1024L,
    maxPartialFilesPerExecutor = 2000,
    maxSqlToBudgetRatio = 1.0,
    minShufflePerExecutorBytes = 64L * 1024L * 1024L,
    minShuffleTimeRatio = 0.05,
    maxSmallMapTaskRatio = 0.7
  )

  def fromProvider(configProvider: TuningConfigProvider): SkipMergePolicyConfig = {
    def readDouble(key: String, fallback: Double): Double = {
      Try(configProvider.getEntry(key).getDefault.trim.toDouble)
        .toOption.filter(v => !v.isNaN && !v.isInfinite && v >= 0.0).getOrElse(fallback)
    }
    def readInt(key: String, fallback: Int): Int = {
      Try(configProvider.getEntry(key).getDefault.trim.toInt)
        .toOption.filter(_ > 0).getOrElse(fallback)
    }
    def readBytes(key: String, fallback: Long): Long = {
      Try(StringUtils.convertMemorySizeToBytes(
        configProvider.getEntry(key).getDefault, Some(ByteUnit.BYTE)))
        .toOption.filter(_ >= 0L).getOrElse(fallback)
    }

    SkipMergePolicyConfig(
      cpuToGpuSizeFactor =
        readDouble(CPU_TO_GPU_SIZE_FACTOR_KEY, default.cpuToGpuSizeFactor),
      maxNonSqlShuffleRatio =
        readDouble(MAX_NON_SQL_SHUFFLE_RATIO_KEY, default.maxNonSqlShuffleRatio),
      maxSingleTaskWriteBytes =
        readBytes(MAX_SINGLE_TASK_WRITE_KEY, default.maxSingleTaskWriteBytes),
      maxSkewTaskWriteBytes =
        readBytes(MAX_SKEW_TASK_WRITE_KEY, default.maxSkewTaskWriteBytes),
      maxPartialFilesPerExecutor =
        readInt(MAX_PARTIAL_FILES_PER_EXECUTOR_KEY, default.maxPartialFilesPerExecutor),
      maxSqlToBudgetRatio =
        readDouble(MAX_SQL_TO_BUDGET_RATIO_KEY, default.maxSqlToBudgetRatio),
      minShufflePerExecutorBytes =
        readBytes(MIN_SHUFFLE_PER_EXECUTOR_KEY, default.minShufflePerExecutorBytes),
      minShuffleTimeRatio =
        readDouble(MIN_SHUFFLE_TIME_RATIO_KEY, default.minShuffleTimeRatio),
      maxSmallMapTaskRatio =
        readDouble(MAX_SMALL_MAP_TASK_RATIO_KEY, default.maxSmallMapTaskRatio)
    )
  }
}

case class SkipMergePolicyInput(
    hasSqlCacheEvidence: Boolean,
    applicationHadOom: Boolean,
    hasContainerOom: Boolean,
    hasShuffleStageSpill: Boolean,
    hasShuffleSkew: Boolean,
    hostLimitMB: Long,
    effectivePinnedMB: Long,
    taskOverheadMB: Long,
    executorCores: Int,
    targetExecutors: Int,
    partialFileMemoryThreshold: Double,
    shuffleSyncEnabled: Boolean,
    evidence: Option[SkipMergeShuffleEvidence],
    targetBatchSizeBytes: Long = SkipMergeShuffleEvidence.DEFAULT_TARGET_BATCH_SIZE_BYTES,
    hasInMemoryTableScan: Boolean = false)

sealed trait SkipMergeDecision {
  def shouldEnable: Boolean
}

object SkipMergeDecision {
  case class Enable(benefitSignals: Seq[String]) extends SkipMergeDecision {
    override def shouldEnable: Boolean = true
  }

  case class Block(reason: String, isStabilityRisk: Boolean) extends SkipMergeDecision {
    override def shouldEnable: Boolean = false
  }
}

/**
 * Pure heuristic policy deciding whether Qualification should recommend
 * `spark.rapids.shuffle.multithreaded.skipMerge=true`.
 *
 * The policy enforces two objectives in order:
 * 1. Stability & correctness: block unverified cache use, pure RDD
 *    shuffles, OOM / failed stages, skew / 2 GiB buffer cliff, FD pressure, host-memory overrun.
 * 2. Performance benefit: require meaningful shuffle volume or shuffle I/O share that fits
 *    within the executor's host memory budget and avoid high-fanout remote lock-contention cases.
 */
object SkipMergeShufflePolicy {
  private val BYTES_PER_MIB: Double = 1024.0 * 1024.0
  private val MIN_SMALL_MAP_TASKS: Int = 64
  private val SMALL_MAP_AMPLIFICATION_LIMIT: Double = 4.0
  private val SMALL_MAP_BUDGET_FRACTION: Double = 0.6
  private val MIN_ABSOLUTE_SHUFFLE_PER_EXEC_MIB: Double = 16.0
  private val SPILL_BUDGET_SAFETY_FACTOR: Double = 0.7
  private val HIGH_FANOUT_WRITE_TIME_CUTOFF: Double = 0.10

  // Buffers survive until SQLExecutionEnd. Count writes once per SQL, not reads plus writes.
  def requiredExecutors(
      evidence: SkipMergeShuffleEvidence,
      hostLimitMB: Long,
      ratio: Double,
      sizeFactor: Double): Option[Int] = {
    val bytes = evidence.maxSqlShuffleWriteBytes
    val budget = hostLimitMB * BYTES_PER_MIB * ratio
    if (bytes <= 0 || hostLimitMB <= 0 || !(ratio > 0 && ratio <= 1) ||
        !(sizeFactor > 0) || sizeFactor.isInfinity) {
      None
    } else {
      Some(math.max(1, math.ceil(bytes * sizeFactor / budget).toInt))
    }
  }

  def evaluate(
      input: SkipMergePolicyInput,
      config: SkipMergePolicyConfig = SkipMergePolicyConfig.default): SkipMergeDecision = {
    // A cache scan alone does not imply reuse of shuffle buffers across SQL executions.
    // Require actual SQL shuffle metrics before applying the normal capacity checks.
    val measuredCacheScan = input.hasInMemoryTableScan &&
      input.evidence.exists(_.maxSqlShuffleWriteBytes > 0L)
    if (input.hasSqlCacheEvidence && !measuredCacheScan) {
      return SkipMergeDecision.Block(
        "SQL cache usage was detected; skipMerge cleans up shuffle buffers on SQLExecutionEnd " +
          "which is unsafe when cached or reused shuffle data may outlive a SQL execution.",
        isStabilityRisk = true)
    }

    if (input.applicationHadOom || input.hasContainerOom) {
      return SkipMergeDecision.Block(
        "Source application experienced OOM failures; skipping skipMerge to avoid additional " +
          "off-heap host memory pressure.",
        isStabilityRisk = true)
    }

    val ev = input.evidence match {
      case Some(e) => e
      case None =>
        return SkipMergeDecision.Enable(Seq.empty)
    }

    if (ev.hasFetchFailedOrFdFailure) {
      return SkipMergeDecision.Block(
        "Source application had FetchFailed, OOM, or file-descriptor stage failures; " +
          "skipping skipMerge for stability.",
        isStabilityRisk = true)
    }

    if (ev.hasFailedStages) {
      return SkipMergeDecision.Block(
        "Source application had failed stages; skipping skipMerge because incomplete execution " +
          "telemetry cannot guarantee safety.",
        isStabilityRisk = true)
    }

    if (ev.totalShuffleWriteBytes <= 0L) {
      return SkipMergeDecision.Block(
        "No shuffle write activity was observed in the event log; skipMerge provides no benefit.",
        isStabilityRisk = false)
    }

    if (ev.nonSqlShuffleWriteRatio > config.maxNonSqlShuffleRatio) {
      val pct = math.round(ev.nonSqlShuffleWriteRatio * 100.0)
      return SkipMergeDecision.Block(
        s"Non-SQL (RDD) shuffles account for $pct% of shuffle write bytes; skipMerge relies on " +
          "SQLExecutionEnd cleanup and may retain non-SQL shuffle buffers.",
        isStabilityRisk = true)
    }

    val estMaxTaskWriteBytes = (ev.maxTaskShuffleWriteBytes.toDouble * config.cpuToGpuSizeFactor)
      .toLong
    val canSplitAcrossBatchHandles =
      !input.hasShuffleSkew &&
        !ev.hasLargeSinglePartitionShuffle &&
        input.targetBatchSizeBytes > 0L &&
        ev.maxStageShuffleReadTasks > 1
    val estMaxHandleWriteBytes = if (canSplitAcrossBatchHandles) {
      math.min(estMaxTaskWriteBytes, input.targetBatchSizeBytes)
    } else {
      estMaxTaskWriteBytes
    }
    if (estMaxHandleWriteBytes >= config.maxSingleTaskWriteBytes) {
      val mb = estMaxHandleWriteBytes / (1024L * 1024L)
      return SkipMergeDecision.Block(
        s"Largest partial-file shuffle handle (~${mb}m) approaches the 2g partial-file host " +
          "buffer limit, risking spill and expansion overhead.",
        isStabilityRisk = true)
    }

    if (input.hasShuffleSkew && estMaxTaskWriteBytes >= config.maxSkewTaskWriteBytes) {
      val mb = estMaxTaskWriteBytes / (1024L * 1024L)
      return SkipMergeDecision.Block(
        s"Shuffle skew detected with large map task output (~${mb}m); skipping skipMerge to " +
          "avoid over-expansion and spill.",
        isStabilityRisk = true)
    }

    val estBatchWriteBytes = if (input.targetBatchSizeBytes > 0L) {
      math.max(1L,
        (input.targetBatchSizeBytes.toDouble *
          SkipMergeShuffleEvidence.MULTI_BATCH_WRITE_TO_BATCH_RATIO).toLong)
    } else {
      0L
    }
    val estMaxSqlPartialFiles = ev.estimateMaxSqlPartialFiles(
      estBatchWriteBytes, config.cpuToGpuSizeFactor)

    val targetExecutors = input.targetExecutors
    if (targetExecutors > 0) {
      val estFilesPerExec = estMaxSqlPartialFiles.toDouble / targetExecutors.toDouble
      if (estFilesPerExec > config.maxPartialFilesPerExecutor) {
        return SkipMergeDecision.Block(
          s"Worst SQL execution produces ~${estFilesPerExec.toInt} partial shuffle files per " +
            s"executor (limit ${config.maxPartialFilesPerExecutor}); skipping skipMerge to " +
            "avoid open file-descriptor pressure if partial files spill.",
          isStabilityRisk = true)
      }
    }

    val estMaxStageWritePerExecMB = if (targetExecutors > 0) {
      (ev.maxStageShuffleWriteBytes.toDouble * config.cpuToGpuSizeFactor) /
        (targetExecutors.toDouble * BYTES_PER_MIB)
    } else {
      0.0
    }
    val estMaxSqlWritePerExecMB = if (targetExecutors > 0) {
      (ev.maxSqlShuffleWriteBytes.toDouble * config.cpuToGpuSizeFactor) /
        (targetExecutors.toDouble * BYTES_PER_MIB)
    } else {
      0.0
    }
    val estMaxSqlAllocPerExecMB = if (targetExecutors > 0) {
      (ev.maxSqlAllocatedFootprintBytes.toDouble * math.max(1.0, config.cpuToGpuSizeFactor)) /
        (targetExecutors.toDouble * BYTES_PER_MIB)
    } else {
      0.0
    }

    if (targetExecutors > 0 && input.hostLimitMB > 0L) {
      val pageableBudgetMB = input.hostLimitMB.toDouble - input.effectivePinnedMB.toDouble -
        input.taskOverheadMB.toDouble * input.executorCores
      val thresholdBudgetMB = input.hostLimitMB.toDouble * input.partialFileMemoryThreshold
      val effectiveShuffleBudgetMB = math.min(pageableBudgetMB, thresholdBudgetMB)

      if (effectiveShuffleBudgetMB <= 0.0) {
        return SkipMergeDecision.Block(
          "No positive host memory budget remains for skipMerge partial-file buffers after " +
            "accounting for pinned pool and task overhead.",
          isStabilityRisk = true)
      }

      if (estMaxStageWritePerExecMB > pageableBudgetMB) {
        return SkipMergeDecision.Block(
          s"Estimated largest shuffle stage (~${estMaxStageWritePerExecMB.toLong}m/executor) " +
            s"exceeds pageable host memory budget (${pageableBudgetMB.toLong}m).",
          isStabilityRisk = true)
      }

      val ratioLimit = if (input.hasShuffleStageSpill) {
        config.maxSqlToBudgetRatio * SPILL_BUDGET_SAFETY_FACTOR
      } else {
        config.maxSqlToBudgetRatio
      }
      val sqlBudgetCapMB = effectiveShuffleBudgetMB * ratioLimit
      if (estMaxSqlWritePerExecMB > sqlBudgetCapMB) {
        return SkipMergeDecision.Block(
          s"Estimated cumulative SQL shuffle write (~${estMaxSqlWritePerExecMB.toLong}m/" +
            s"executor) exceeds effective skipMerge memory budget (${sqlBudgetCapMB.toLong}m), " +
            "risking high spill or FILE_ONLY random-read fallback.",
          isStabilityRisk = true)
      }

      val amplification = if (estMaxSqlWritePerExecMB > 0.0) {
        estMaxSqlAllocPerExecMB / estMaxSqlWritePerExecMB
      } else {
        0.0
      }
      if (ev.smallMapTaskCount >= MIN_SMALL_MAP_TASKS &&
          ev.smallMapTaskRatio >= config.maxSmallMapTaskRatio &&
          amplification >= SMALL_MAP_AMPLIFICATION_LIMIT &&
          estMaxSqlAllocPerExecMB > effectiveShuffleBudgetMB * SMALL_MAP_BUDGET_FRACTION) {
        val pct = math.round(ev.smallMapTaskRatio * 100.0)
        return SkipMergeDecision.Block(
          s"Small shuffle map tasks ($pct% < 4m) cause ~${amplification.toInt}x 32m initial " +
            s"buffer memory amplification (~${estMaxSqlAllocPerExecMB.toLong}m/executor).",
          isStabilityRisk = true)
      }
    }

    val minShufflePerExecMB = config.minShufflePerExecutorBytes.toDouble / BYTES_PER_MIB
    val absoluteMinShuffleMB = math.min(minShufflePerExecMB, MIN_ABSOLUTE_SHUFFLE_PER_EXEC_MIB)
    if (targetExecutors > 0 && !input.shuffleSyncEnabled) {
      if (estMaxSqlWritePerExecMB < absoluteMinShuffleMB) {
        return SkipMergeDecision.Block(
          s"Shuffle volume (~${estMaxSqlWritePerExecMB.toLong}m/executor) is below the " +
            s"${absoluteMinShuffleMB.toLong}m floor for skipMerge to provide meaningful benefit.",
          isStabilityRisk = false)
      }
      if (estMaxSqlWritePerExecMB < minShufflePerExecMB &&
          ev.shuffleTimeRatio < config.minShuffleTimeRatio) {
        val timePct = math.round(ev.shuffleTimeRatio * 100.0)
        return SkipMergeDecision.Block(
          s"Shuffle volume (~${estMaxSqlWritePerExecMB.toLong}m/executor) and shuffle time " +
            s"share ($timePct%) are too small for skipMerge to provide meaningful benefit.",
          isStabilityRisk = false)
      }
    }

    val hasTargetHighFanoutRemoteStage = if (targetExecutors > 0) {
      val targetRemoteReadRatio = (targetExecutors - 1).toDouble / targetExecutors.toDouble
      estMaxTaskWriteBytes >= SkipMergeShuffleEvidence.LARGE_MAP_WRITE_BYTES &&
        ev.maxStageShuffleReadTasks >= SkipMergeShuffleEvidence.HIGH_FANOUT_REDUCE_TASKS &&
        targetRemoteReadRatio >= SkipMergeShuffleEvidence.HIGH_REMOTE_READ_RATIO
    } else {
      ev.hasLargeHighFanoutRemoteStage
    }
    if (hasTargetHighFanoutRemoteStage &&
        ev.shuffleWriteTimeRatio < HIGH_FANOUT_WRITE_TIME_CUTOFF) {
      return SkipMergeDecision.Block(
        "High-fanout remote shuffle reads from large map outputs risk 64 KiB heap-copy and " +
          "handle-lock contention outweighing merge savings.",
        isStabilityRisk = false)
    }

    val signals = ArrayBuffer.empty[String]
    if (ev.hasEstimatedMultiBatchMap || estMaxSqlPartialFiles > ev.maxSqlShuffleMapTasks.toLong) {
      signals += "multi-batch map outputs"
    }
    if (input.shuffleSyncEnabled) {
      signals += "spark.shuffle.sync enabled"
    }
    if (ev.shuffleTimeRatio >= config.minShuffleTimeRatio) {
      signals += s"shuffle time share ${math.round(ev.shuffleTimeRatio * 100.0)}%"
    }
    if (signals.isEmpty && estMaxSqlWritePerExecMB >= minShufflePerExecMB) {
      signals += s"~${estMaxSqlWritePerExecMB.toLong}m/executor memory-resident shuffle"
    }
    SkipMergeDecision.Enable(signals.toSeq)
  }
}
