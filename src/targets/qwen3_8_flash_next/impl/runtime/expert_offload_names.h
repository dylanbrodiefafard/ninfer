#pragma once

// Flash-Next runs its routed experts through the shared expert-offload runtime
// (src/runtime/expert_offload): residency, slot directories, rounds, the helper set and movement.
// Its Program, Forward and tests name those types unqualified inside the target namespace; this
// header declares them there, so they also hide same-named outer declarations (for example the
// public ninfer::ExpertResidency mode).

#include "config.h"
#include "runtime/expert_offload/round_geometry.h"
#include "runtime/expert_offload/flex_record.h"
#include "runtime/expert_offload/expert_model.h"
#include "runtime/expert_offload/expert_directory.h"
#include "runtime/expert_offload/expert_movement_policy.h"
#include "runtime/expert_offload/expert_residency.h"
#include "runtime/expert_offload/moe_residency_entries.h"
#include "runtime/expert_offload/expert_route_profile.h"
#include "runtime/expert_offload/expert_side_table.h"
#include "runtime/expert_offload/helper_round_split.h"
#include "runtime/expert_offload/round_timing.h"
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
#    include "runtime/expert_offload/expert_helper.h"
#    include "runtime/expert_offload/expert_helper_placement.h"
#    include "runtime/expert_offload/expert_helper_upload.h"
#    include "runtime/expert_offload/expert_helper_set.h"
#    include "runtime/expert_offload/expert_movement.h"
#    include "runtime/expert_offload/expert_movement_cuda_hip.h"
#endif

namespace ninfer::targets::qwen3_8_flash_next {

using ::ninfer::runtime::expert_offload::kMoeOffloadLayers;
using ::ninfer::runtime::expert_offload::kExpertRoundMaxRows;
using ::ninfer::runtime::expert_offload::kExpertRoundMaxWidth;
using ::ninfer::runtime::expert_offload::WarmFlexRecord;
using ::ninfer::runtime::expert_offload::ExpertLayerRecords;
using ::ninfer::runtime::expert_offload::MoeExpertRecords;
using ::ninfer::runtime::expert_offload::ExpertCommitEntry;
using ::ninfer::runtime::expert_offload::ExpertResidency;
using ::ninfer::runtime::expert_offload::ExpertOffloadModel;
using ::ninfer::runtime::expert_offload::ExpertSlotPlan;
using ::ninfer::runtime::expert_offload::ExpertDirectory;
using ::ninfer::runtime::expert_offload::ExpertLocation;
using ::ninfer::runtime::expert_offload::ExpertMoveError;
using ::ninfer::runtime::expert_offload::ExpertResidencyMode;
using ::ninfer::runtime::expert_offload::ExpertSlot;
using ::ninfer::runtime::expert_offload::ExpertSlotId;
using ::ninfer::runtime::expert_offload::ExpertCommit;
using ::ninfer::runtime::expert_offload::ExpertRecordClass;
using ::ninfer::runtime::expert_offload::kExpertLocations;
using ::ninfer::runtime::expert_offload::kMoeClassBytes;
using ::ninfer::runtime::expert_offload::kMoeExpertClasses;
using ::ninfer::runtime::expert_offload::kMoeRamSlackBytes;
using ::ninfer::runtime::expert_offload::kMoeRamSlackSlots;
using ::ninfer::runtime::expert_offload::moe_codec;
using ::ninfer::runtime::expert_offload::moe_commit_entry;
using ::ninfer::runtime::expert_offload::moe_durable_expert_entry;
using ::ninfer::runtime::expert_offload::moe_durable_host_entry;
using ::ninfer::runtime::expert_offload::moe_mirror_record;
using ::ninfer::runtime::expert_offload::moe_record_class;
using ::ninfer::runtime::expert_offload::moe_write_bitsets;
using ::ninfer::runtime::expert_offload::ExpertExchange;
using ::ninfer::runtime::expert_offload::ExpertExchangeKind;
using ::ninfer::runtime::expert_offload::ExpertMovementParams;
using ::ninfer::runtime::expert_offload::ExpertMovementPlan;
using ::ninfer::runtime::expert_offload::ExpertMovementPolicy;
using ::ninfer::runtime::expert_offload::ExpertRamLookups;
using ::ninfer::runtime::expert_offload::ExpertHostStore;
using ::ninfer::runtime::expert_offload::ExpertTiers;
using ::ninfer::runtime::expert_offload::kExpertHostChunkBytes;
using ::ninfer::runtime::expert_offload::kExpertLayers;
using ::ninfer::runtime::expert_offload::kExpertReferenceLimit;
using ::ninfer::runtime::expert_offload::kFrequencyHalvingSlots;
using ::ninfer::runtime::expert_offload::kMirrorAdmitCount;
using ::ninfer::runtime::expert_offload::kNvfp4BudgetPercent;
using ::ninfer::runtime::expert_offload::kRoutedExperts;
using ::ninfer::runtime::expert_offload::plan_expert_slots;
using ::ninfer::runtime::expert_offload::ExpertMovementEpoch;
using ::ninfer::runtime::expert_offload::ExpertMovementTelemetry;
using ::ninfer::runtime::expert_offload::ExpertRouteProfile;
using ::ninfer::runtime::expert_offload::ExpertServedFrom;
using ::ninfer::runtime::expert_offload::kExpertServedFromClasses;
using ::ninfer::runtime::expert_offload::reserve_expert_route_profile;
using ::ninfer::runtime::expert_offload::write_expert_route_profile;
using ::ninfer::runtime::expert_offload::ExpertSideTable;
using ::ninfer::runtime::expert_offload::expert_side_class;
using ::ninfer::runtime::expert_offload::kExpertSideClasses;
using ::ninfer::runtime::expert_offload::parse_expert_side_table;
using ::ninfer::runtime::expert_offload::read_expert_side_table;
using ::ninfer::runtime::expert_offload::HelperPipeline;
using ::ninfer::runtime::expert_offload::HelperRoundSplit;
using ::ninfer::runtime::expert_offload::RoundSchedule;
using ::ninfer::runtime::expert_offload::helper_first_half_rows;
using ::ninfer::runtime::expert_offload::helper_round_pipelined;
using ::ninfer::runtime::expert_offload::kHelperPipelineMinRows;
using ::ninfer::runtime::expert_offload::kHelperPipelineMinWidth;
using ::ninfer::runtime::expert_offload::LayerPackets;
using ::ninfer::runtime::expert_offload::LayerTimes;
using ::ninfer::runtime::expert_offload::PacketCounts;
using ::ninfer::runtime::expert_offload::RoundEnds;
using ::ninfer::runtime::expert_offload::RoundShape;
using ::ninfer::runtime::expert_offload::RoundSides;
using ::ninfer::runtime::expert_offload::RoundTimingLedger;
using ::ninfer::runtime::expert_offload::TailDemand;
using ::ninfer::runtime::expert_offload::helper_round_sides;
using ::ninfer::runtime::expert_offload::invalid_helper_round;
using ::ninfer::runtime::expert_offload::link_5090_bytes;
using ::ninfer::runtime::expert_offload::link_r9700_bytes;
using ::ninfer::runtime::expert_offload::primary_round_sides;
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
using ::ninfer::runtime::expert_offload::ExpertHelper;
using ::ninfer::runtime::expert_offload::ExpertHelperCudaView;
using ::ninfer::runtime::expert_offload::ExpertHelperMemory;
using ::ninfer::runtime::expert_offload::ExpertHelperRole;
using ::ninfer::runtime::expert_offload::ExpertRoundPanels;
using ::ninfer::runtime::expert_offload::MirrorReadback;
using ::ninfer::runtime::expert_offload::kHelperPrefillMaxTokens;
using ::ninfer::runtime::expert_offload::ExpertBankBudget;
using ::ninfer::runtime::expert_offload::ExpertBankOrder;
using ::ninfer::runtime::expert_offload::ExpertColdBank;
using ::ninfer::runtime::expert_offload::ExpertColdBankEmpty;
using ::ninfer::runtime::expert_offload::ExpertHelperPlacement;
using ::ninfer::runtime::expert_offload::ExpertPlacementTier;
using ::ninfer::runtime::expert_offload::expert_record_checksum;
using ::ninfer::runtime::expert_offload::plan_expert_helper;
using ::ninfer::runtime::expert_offload::plan_expert_helper_pair;
using ::ninfer::runtime::expert_offload::ExpertHelperUploadStats;
using ::ninfer::runtime::expert_offload::ExpertHelperUploader;
using ::ninfer::runtime::expert_offload::ExpertHelperInstances;
using ::ninfer::runtime::expert_offload::ExpertHelperSet;
using ::ninfer::runtime::expert_offload::ExpertHelperSetOptions;
using ::ninfer::runtime::expert_offload::ExpertHelperTwoInstanceEnd;
using ::ninfer::runtime::expert_offload::kExpertHelperTestBankBytes;
using ::ninfer::runtime::expert_offload::ExpertMoveEdge;
using ::ninfer::runtime::expert_offload::ExpertMovement;
using ::ninfer::runtime::expert_offload::ExpertMovementDevice;
using ::ninfer::runtime::expert_offload::ExpertMovementStats;
using ::ninfer::runtime::expert_offload::ExpertMovementCudaHip;
#endif

// Flash-Next's expert layers, lanes and widest verification chain are the offload round geometry.
static_assert(kLayers == kMoeOffloadLayers && kMaxLanes == kExpertRoundMaxRows &&
              kDflashWidth == kExpertRoundMaxWidth);

} // namespace ninfer::targets::qwen3_8_flash_next
