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

package com.nvidia.spark.rapids

import org.apache.spark.scheduler.SparkListenerEvent
import org.apache.spark.sql.rapids.tool.annotation.ToolsReflection

/**
 * Mirror of spark-rapids SparkRapidsShuffleDiskSavingsEvent so Spark's JsonProtocol
 * can deserialize skipMerge shuffle disk savings events from GPU event logs.
 *
 * @param shuffleId The shuffle ID being unregistered
 * @param bytesFromMemory Bytes served from host memory (never spilled to disk)
 * @param bytesFromDisk Bytes served from disk (spilled or forced file-only)
 * @param numExpansions Number of partial-file buffer expansions
 * @param numSpills Number of partial-file buffers spilled to disk
 * @param numForcedFileOnly Number of partial-file buffers forced into file-only mode
 */
case class SparkRapidsShuffleDiskSavingsEvent(
  shuffleId: Int,
  bytesFromMemory: Long,
  bytesFromDisk: Long,
  numExpansions: Int = 0,
  numSpills: Int = 0,
  numForcedFileOnly: Int = 0
) extends SparkListenerEvent {
  @ToolsReflection("BD-3.2.1", "Ignore")
  override val eventTime: Long = 0
  @ToolsReflection("BD-3.2.1", "Ignore")
  override val eventType: String = ""
}

case class ShuffleDiskSavingsSummary(
  eventCount: Int,
  distinctShuffleCount: Int,
  bytesFromMemory: Long,
  bytesFromDisk: Long,
  numExpansions: Long,
  numSpills: Long,
  numForcedFileOnly: Long
) {
  def totalBytes: Long = bytesFromMemory + bytesFromDisk

  def memoryHitRatio: Double = {
    val total = totalBytes
    if (total > 0L) bytesFromMemory.toDouble / total.toDouble else 0.0
  }
}

object ShuffleDiskSavingsSummary {
  def fromEvents(
      events: Seq[SparkRapidsShuffleDiskSavingsEvent]): Option[ShuffleDiskSavingsSummary] = {
    if (events.isEmpty) {
      None
    } else {
      var bytesFromMemory = 0L
      var bytesFromDisk = 0L
      var numExpansions = 0L
      var numSpills = 0L
      var numForcedFileOnly = 0L
      val shuffleIds = scala.collection.mutable.HashSet.empty[Int]
      events.foreach { e =>
        shuffleIds += e.shuffleId
        bytesFromMemory += e.bytesFromMemory
        bytesFromDisk += e.bytesFromDisk
        numExpansions += e.numExpansions
        numSpills += e.numSpills
        numForcedFileOnly += e.numForcedFileOnly
      }
      Some(ShuffleDiskSavingsSummary(
        eventCount = events.size,
        distinctShuffleCount = shuffleIds.size,
        bytesFromMemory = bytesFromMemory,
        bytesFromDisk = bytesFromDisk,
        numExpansions = numExpansions,
        numSpills = numSpills,
        numForcedFileOnly = numForcedFileOnly
      ))
    }
  }
}
