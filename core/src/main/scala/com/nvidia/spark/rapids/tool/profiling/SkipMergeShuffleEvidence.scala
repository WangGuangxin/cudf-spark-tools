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

package com.nvidia.spark.rapids.tool.profiling

import scala.collection.mutable

import org.apache.spark.sql.rapids.tool.qualification.QualificationAppInfo

case class SqlShuffleSummary(
    mapTasks: Int,
    writeBytes: Long,
    largeTaskWriteGroups: Seq[(Long, Int)] = Seq.empty) {

  def estimatePartialFiles(
      batchWriteBytes: Long,
      cpuToGpuSizeFactor: Double): Long = {
    if (batchWriteBytes <= 0L) {
      mapTasks.toLong
    } else {
      val extraHandles = largeTaskWriteGroups.foldLeft(0L) { case (acc, (bytes, count)) =>
        val estTaskWrite = bytes.toDouble * cpuToGpuSizeFactor
        val batchesPerTask =
          math.max(1L, math.ceil(estTaskWrite / batchWriteBytes.toDouble).toLong)
        val extra = (batchesPerTask - 1L) * count.toLong
        SkipMergeShuffleEvidence.saturatingAdd(acc, extra)
      }
      SkipMergeShuffleEvidence.saturatingAdd(mapTasks.toLong, extraHandles)
    }
  }
}

/**
 * Aggregated shuffle evidence extracted from an event log to evaluate whether enabling
 * `spark.rapids.shuffle.multithreaded.skipMerge` is safe and likely to improve performance.
 */
case class SkipMergeShuffleEvidence(
    totalShuffleWriteBytes: Long,
    totalShuffleReadBytes: Long,
    nonSqlShuffleWriteBytes: Long,
    maxSqlShuffleWriteBytes: Long,
    maxSqlAllocatedFootprintBytes: Long,
    maxSqlShuffleMapTasks: Int,
    maxStageShuffleWriteBytes: Long,
    maxStageShuffleReadBytes: Long,
    maxTaskShuffleWriteBytes: Long,
    smallMapTaskCount: Int,
    totalShuffleMapTaskCount: Int,
    totalShuffleWriteTimeMs: Long,
    totalShuffleReadFetchWaitTimeMs: Long,
    totalStageRunTimeMs: Long,
    hasFailedStages: Boolean,
    hasFetchFailedOrFdFailure: Boolean,
    hasEstimatedMultiBatchMap: Boolean,
    maxStageShuffleReadTasks: Int,
    sqlShuffleSummaries: Seq[SqlShuffleSummary] = Seq.empty,
    hasLargeSinglePartitionShuffle: Boolean = false,
    peakStageWindowBytes: Option[Long] = None) {

  def shuffleSizingBytes: Long = peakStageWindowBytes.getOrElse(maxSqlShuffleWriteBytes)

  def estimateMaxSqlPartialFiles(
      batchWriteBytes: Long,
      cpuToGpuSizeFactor: Double): Long = {
    if (batchWriteBytes <= 0L) {
      maxSqlShuffleMapTasks.toLong
    } else if (sqlShuffleSummaries.nonEmpty) {
      sqlShuffleSummaries.iterator
        .map(_.estimatePartialFiles(batchWriteBytes, cpuToGpuSizeFactor))
        .foldLeft(maxSqlShuffleMapTasks.toLong)(math.max)
    } else {
      val estTotalWrite = maxSqlShuffleWriteBytes.toDouble * cpuToGpuSizeFactor
      val minBatchesFromVolume = math.ceil(estTotalWrite / batchWriteBytes.toDouble).toLong
      math.max(maxSqlShuffleMapTasks.toLong, minBatchesFromVolume)
    }
  }

  def nonSqlShuffleWriteRatio: Double = {
    if (totalShuffleWriteBytes > 0L) {
      nonSqlShuffleWriteBytes.toDouble / totalShuffleWriteBytes.toDouble
    } else {
      0.0
    }
  }

  def smallMapTaskRatio: Double = {
    if (totalShuffleMapTaskCount > 0) {
      smallMapTaskCount.toDouble / totalShuffleMapTaskCount.toDouble
    } else {
      0.0
    }
  }

  def shuffleTimeRatio: Double = {
    if (totalStageRunTimeMs > 0L) {
      (totalShuffleWriteTimeMs + totalShuffleReadFetchWaitTimeMs).toDouble /
        totalStageRunTimeMs.toDouble
    } else {
      0.0
    }
  }
}

object SkipMergeShuffleEvidence {
  // Matches SpillablePartialFileHandle default initial buffer size (32 MiB) and predictive
  // expansion safety margin (1.2x) in spark-rapids.
  val INITIAL_PARTIAL_BUFFER_BYTES: Long = 32L * 1024L * 1024L
  val BUFFER_EXPANSION_MARGIN: Double = 1.2
  val SMALL_MAP_TASK_BYTES: Long = 4L * 1024L * 1024L
  val LARGE_MAP_WRITE_BYTES: Long = 512L * 1024L * 1024L
  val DEFAULT_TARGET_BATCH_SIZE_BYTES: Long = 1024L * 1024L * 1024L
  val MULTI_BATCH_WRITE_TO_BATCH_RATIO: Double = 0.5
  private val DEFAULT_MULTI_BATCH_INPUT_BYTES: Long = 1024L * 1024L * 1024L
  private val DEFAULT_MULTI_BATCH_WRITE_BYTES: Long = 512L * 1024L * 1024L
  private val MIN_LARGE_MAP_TASK_RECORD_BYTES: Long = 64L * 1024L * 1024L

  private val CRITICAL_FAILURE_MARKERS: Seq[String] = Seq(
    "fetchfailed",
    "too many open files",
    "outofmemoryerror",
    "container killed",
    "exit code 137"
  )

  private[tool] case class StageWrite(
      sqlId: Long, stageId: Int, submitted: Option[Long], bytes: Long)

  // Approximate the active shuffle volume within one SQL execution. Zero-write stages
  // occupy a window slot. If timestamps are incomplete, order the entire SQL by stage ID.
  private[tool] def peakThreeStageBytes(stages: Seq[StageWrite]): Long = {
    stages.groupBy(_.sqlId).valuesIterator.map { sqlStages =>
      val ordered = if (sqlStages.forall(_.submitted.isDefined)) {
        sqlStages.sortBy(s => (s.submitted, s.stageId))
      } else {
        sqlStages.sortBy(_.stageId)
      }
      ordered.iterator.map(_.bytes).sliding(3)
        .map(_.foldLeft(0L)(saturatingAdd)).max
    }.foldLeft(0L)(math.max)
  }

  private case class SqlShuffleTotals(
      var writeBytes: Long = 0L,
      var allocatedFootprintBytes: Long = 0L,
      var mapTasks: Int = 0,
      largeTaskWriteGroups: mutable.ArrayBuffer[(Long, Int)] = mutable.ArrayBuffer.empty)

  private def isCriticalFailureReason(reason: String): Boolean = {
    if (reason == null || reason.isEmpty) {
      false
    } else {
      val lower = reason.toLowerCase
      CRITICAL_FAILURE_MARKERS.exists(lower.contains)
    }
  }

  private[profiling] def saturatingAdd(a: Long, b: Long): Long = {
    val sum = a + b
    if (b > 0L && sum < a) Long.MaxValue else sum
  }

  def fromQualificationApp(
      appInfo: QualificationAppInfo,
      stageAggs: Seq[StageAggTaskMetricsProfileResult]): Option[SkipMergeShuffleEvidence] = {
    if (appInfo == null || appInfo.gpuMode) {
      return None
    }

    val failedStages = appInfo.stageManager.getFailedStages.toSeq
    val hasFailedStages = failedStages.nonEmpty
    val hasFetchFailedOrFdFailure =
      failedStages.exists(s => isCriticalFailureReason(s.getFailureReason))

    val stageToSqlId = mutable.HashMap.empty[Int, Long]
    appInfo.sqlIdToStages.foreach { case (sqlId, stageIds) =>
      stageIds.foreach(stageId => stageToSqlId.put(stageId, sqlId))
    }
    appInfo.stageIdToSqlID.foreach { case (stageId, sqlId) =>
      stageToSqlId.put(stageId, sqlId)
    }

    val submitted = appInfo.stageManager.getAllStages.iterator.map { stage =>
      stage.stageInfo.stageId -> stage.stageInfo.submissionTime
    }.toMap
    val stageWrites = stageAggs.filter(_.numTasks > 0).flatMap { row =>
      val id = row.id.toInt
      stageToSqlId.get(id).map(StageWrite(_, id, submitted.get(id).flatten, row.swBytesWrittenSum))
    }

    var totalShuffleWriteBytes = 0L
    var totalShuffleReadBytes = 0L
    var nonSqlShuffleWriteBytes = 0L
    var maxStageShuffleWriteBytes = 0L
    var maxStageShuffleReadBytes = 0L
    var maxTaskShuffleWriteBytes = 0L
    var smallMapTaskCount = 0
    var totalShuffleMapTaskCount = 0
    var totalShuffleWriteTimeMs = 0L
    var totalShuffleReadFetchWaitTimeMs = 0L
    var totalStageRunTimeMs = 0L
    var maxStageShuffleReadTasks = 0
    var hasEstimatedMultiBatchMap = false
    var hasLargeSinglePartitionShuffle = false

    val sqlTotals = mutable.HashMap.empty[Long, SqlShuffleTotals]

    stageAggs.foreach { row =>
      totalShuffleWriteBytes = saturatingAdd(totalShuffleWriteBytes, row.swBytesWrittenSum)
      totalShuffleReadBytes = saturatingAdd(totalShuffleReadBytes, row.srTotalBytesReadSum)
      totalShuffleWriteTimeMs = saturatingAdd(totalShuffleWriteTimeMs, row.swWriteTimeSum)
      totalShuffleReadFetchWaitTimeMs =
        saturatingAdd(totalShuffleReadFetchWaitTimeMs, row.srFetchWaitTimeSum)
      totalStageRunTimeMs = saturatingAdd(totalStageRunTimeMs, row.executorRunTimeSum)

      if (row.swBytesWrittenSum > maxStageShuffleWriteBytes) {
        maxStageShuffleWriteBytes = row.swBytesWrittenSum
      }
      if (row.srTotalBytesReadSum > maxStageShuffleReadBytes) {
        maxStageShuffleReadBytes = row.srTotalBytesReadSum
      }

      if (row.srTotalBytesReadSum > 0L) {
        if (row.numTasks > maxStageShuffleReadTasks) {
          maxStageShuffleReadTasks = row.numTasks
        }
        if (row.srTotalBytesReadSum >= LARGE_MAP_WRITE_BYTES && row.numTasks == 1) {
          hasLargeSinglePartitionShuffle = true
        }
      }

      if (row.swBytesWrittenSum > 0L) {
        val stageId = row.id.toInt
        val tasks = appInfo.taskManager.getAllTasksStageAttempt(stageId).iterator
          .filter(t => t.successful && !t.speculative && t.sw_bytesWritten > 0L)
          .toSeq

        var stageAllocatedFootprint = 0L
        var stageMapTasks = 0
        val stageLargeTaskWriteGroups = mutable.ArrayBuffer.empty[(Long, Int)]
        if (tasks.nonEmpty) {
          tasks.foreach { t =>
            stageMapTasks += 1
            totalShuffleMapTaskCount += 1
            if (t.sw_bytesWritten > maxTaskShuffleWriteBytes) {
              maxTaskShuffleWriteBytes = t.sw_bytesWritten
            }
            if (t.sw_bytesWritten < SMALL_MAP_TASK_BYTES) {
              smallMapTaskCount += 1
            }
            if (t.sw_bytesWritten >= MIN_LARGE_MAP_TASK_RECORD_BYTES) {
              stageLargeTaskWriteGroups += ((t.sw_bytesWritten, 1))
            }
            val taskAlloc = math.max(
              INITIAL_PARTIAL_BUFFER_BYTES,
              (t.sw_bytesWritten.toDouble * BUFFER_EXPANSION_MARGIN).toLong)
            stageAllocatedFootprint = saturatingAdd(stageAllocatedFootprint, taskAlloc)
            if (t.input_bytesRead >= DEFAULT_MULTI_BATCH_INPUT_BYTES ||
                t.sw_bytesWritten >= DEFAULT_MULTI_BATCH_WRITE_BYTES) {
              hasEstimatedMultiBatchMap = true
            }
          }
        } else {
          stageMapTasks = math.max(1, row.numTasks)
          totalShuffleMapTaskCount += stageMapTasks
          val avgTaskWrite = row.swBytesWrittenSum / stageMapTasks
          if (avgTaskWrite > maxTaskShuffleWriteBytes) {
            maxTaskShuffleWriteBytes = avgTaskWrite
          }
          if (avgTaskWrite < SMALL_MAP_TASK_BYTES) {
            smallMapTaskCount += stageMapTasks
          }
          if (avgTaskWrite >= MIN_LARGE_MAP_TASK_RECORD_BYTES) {
            stageLargeTaskWriteGroups += ((avgTaskWrite, stageMapTasks))
          }
          val minInitial = stageMapTasks.toLong * INITIAL_PARTIAL_BUFFER_BYTES
          val expanded = (row.swBytesWrittenSum.toDouble * BUFFER_EXPANSION_MARGIN).toLong
          stageAllocatedFootprint = math.max(minInitial, expanded)
          if (row.inputBytesReadMax >= DEFAULT_MULTI_BATCH_INPUT_BYTES ||
              avgTaskWrite >= DEFAULT_MULTI_BATCH_WRITE_BYTES) {
            hasEstimatedMultiBatchMap = true
          }
        }

        stageToSqlId.get(stageId) match {
          case Some(sqlId) =>
            val totals = sqlTotals.getOrElseUpdate(sqlId, SqlShuffleTotals())
            totals.writeBytes = saturatingAdd(totals.writeBytes, row.swBytesWrittenSum)
            totals.allocatedFootprintBytes =
              saturatingAdd(totals.allocatedFootprintBytes, stageAllocatedFootprint)
            totals.mapTasks += stageMapTasks
            totals.largeTaskWriteGroups ++= stageLargeTaskWriteGroups
          case None =>
            nonSqlShuffleWriteBytes =
              saturatingAdd(nonSqlShuffleWriteBytes, row.swBytesWrittenSum)
        }
      }
    }

    var maxSqlShuffleWriteBytes = 0L
    var maxSqlAllocatedFootprintBytes = 0L
    var maxSqlShuffleMapTasks = 0
    val sqlShuffleSummaries = sqlTotals.values.map { totals =>
      if (totals.writeBytes > maxSqlShuffleWriteBytes) {
        maxSqlShuffleWriteBytes = totals.writeBytes
      }
      if (totals.allocatedFootprintBytes > maxSqlAllocatedFootprintBytes) {
        maxSqlAllocatedFootprintBytes = totals.allocatedFootprintBytes
      }
      if (totals.mapTasks > maxSqlShuffleMapTasks) {
        maxSqlShuffleMapTasks = totals.mapTasks
      }
      SqlShuffleSummary(
        mapTasks = totals.mapTasks,
        writeBytes = totals.writeBytes,
        largeTaskWriteGroups = totals.largeTaskWriteGroups.toSeq)
    }.toSeq

    Some(SkipMergeShuffleEvidence(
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
      hasLargeSinglePartitionShuffle = hasLargeSinglePartitionShuffle,
      peakStageWindowBytes =
        if (stageWrites.isEmpty) None else Some(peakThreeStageBytes(stageWrites))
    ))
  }
}
