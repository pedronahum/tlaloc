// Copyright 2026 Pedro N. Rodriguez
// SPDX-License-Identifier: Apache-2.0
//
// Sequence mode of the tlaloc backend: a model whose config.pbtxt names a
// Tlaloc serving artifact manifest (parameter "serving_manifest") and uses
// Triton's sequence batcher. The backend keeps each sequence's KV pages and
// length, keyed by correlation ID, and chooses the artifact entry (prefill or
// decode, batch and context bucket) for every request itself. A client sends
// token ids and gets the logits of the last one back.
//
// An artifact with a windowed KV pool (tlaloc-serving-v3) has a second pool
// class for its sliding-window layers. Each sequence holds a ring of at most
// ring_pages pages of it: logical block b is on the ring's page b % ring_pages,
// so position p is written over position p - ring_pages * block_size, which
// has left the window. A request is split into calls of at most
// ring_pages * block_size - min(start, window - 1) tokens, so that no call
// writes over a position one of its own rows still reads.
//
// A speculative artifact's DFlash2 draft layers can keep rings too
// (model.draftWindowedKv), one class per window, after the target's in the
// order slots name them (windowClass). A draft call also writes its query
// rows after its tokens (trailingRows), which the split counts as tokens.
//
// An artifact with linear-attention layers (tlaloc-serving-v4) keeps, for
// each of those layers, a conv and a recurrent state per sequence instead of
// KV pages. Each sequence takes one state slot when it starts and holds it to
// its end; every call is handed each row's slot (STATE_SLOTS). A sequence
// starting at position 0 starts from zero state, so a slot is reused without
// clearing. Slots are reclaimed from idle sequences as pages are, and a
// sequence that finds none free is refused by name (UNAVAILABLE).
//
// When a sequence needs pages the pool does not have, the backend reclaims
// pages from sequences Triton has ended without telling it (idle for longer
// than the reclaim rule in sequence_mode.cc; every request Triton hands over,
// refused or not, counts as activity), least recently active first, and
// only as many as the request needs. It never takes pages from a sequence
// Triton still holds: if reclaiming is not enough the request is refused by
// name (UNAVAILABLE), the refusal lists the sequences holding pages, and a
// sequence refused mid-generation keeps its pages and KV, so the same request
// can be sent again once pages are free. There is no preemption of live
// sequences (swapping their KV out or recomputing it later).
//
// The requests of several tokens that arrive in one batch (the prompts of
// sequences started together) are prefilled together: an artifact with
// prefill entries of batch > 1 runs the prompts of a context bucket in one
// call, each right-aligned in its own row.
//
// Batching (parameter "backend_batching", true unless set to false): the
// backend takes each request as soon as Triton hands it over and forms its
// own batches on a thread of the instance. A batch runs as soon as every
// sequence that took a decode step in the previous batch (and is still held)
// has its next request in, or once the first request of the batch has waited
// "cohort_wait_microseconds" (default 20000) for them. A lone sequence never
// waits, and sequences decoding together keep running together whatever the
// spread of their clients' replies. A prompt (a request of several tokens)
// waits up to "prompt_wait_microseconds" (default 2000) after it arrived for
// prompts sent with it, which are then prefilled together. With backend_batching false, each batch
// is the one Triton's sequence batcher formed (max_queue_delay_microseconds).

#pragma once

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "pjrt_runtime.h"
#include "triton/backend/backend_common.h"
#include "triton/core/tritonbackend.h"

namespace triton { namespace backend { namespace tlaloc {

// One tensor of an entry's signature, as the manifest describes it.
struct SlotSpec {
  std::string name;
  std::string role;  // DecodeSlotRole name: TOKEN_IDS, ..., KV_POOL_IN, WEIGHT, LOGITS, KV_POOL_OUT
  tlaloc_triton::DType dtype = tlaloc_triton::DType::UNSUPPORTED;
  std::vector<int64_t> dims;
  // A window slot's class: model.windowedKv, then model.draftWindowedKv's in order.
  int window_class = 0;
};

// A windowed KV pool class: its pools' pages, the ring each sequence holds, and the
// positions a call writes after its tokens (a draft's query rows).
struct WindowClass {
  int window = 0;
  int num_blocks = 0;
  int ring_pages = 0;
  int trailing_rows = 0;
  std::vector<int> layers;
};

// One compiled ladder point of the artifact.
struct ServingEntrySpec {
  bool prefill = false;
  int batch = 0;
  int context = 0;
  int tokens_per_seq = 0;
  int max_blocks = 0;
  // A packed prefill entry: its row-wise ops take this many live tokens (0: B x T rows).
  int packed_tokens = 0;
  // Speculative: the drafts a step of this entry checks and returns (a verify entry's
  // tokens_per_seq - 1, at most the model's; a prefill entry drafts the model's count).
  int drafts = 0;
  std::string id;         // e.g. decode_b4_c64
  std::string body_path;  // relative to the version directory
  std::string entry_point;
  std::vector<SlotSpec> inputs;
  std::vector<SlotSpec> outputs;
  // For each output, the index of the input it replaces (KV_POOL_OUT), or -1.
  std::vector<int> replaces;
  // A speculative entry's chained inputs (NEXT_TOKEN_IDS ...): for each input
  // role they feed (TOKEN_IDS ...), the output index; empty when the artifact
  // has none.
  std::map<std::string, size_t> chain;
  tlaloc_triton::PjrtExecutable* executable = nullptr;
};

class SequenceModel {
 public:
  // Reads the manifest named by the model's "serving_manifest" parameter and
  // checks config.pbtxt against it; then, and only then, gets a PJRT client
  // from `acquire`, compiles every entry and uploads the staged weights.
  static TRITONSERVER_Error* Load(
      const std::string& model_name, const std::string& version_dir,
      const std::string& manifest_file, triton::common::TritonJson::Value& config,
      const std::function<TRITONSERVER_Error*(std::shared_ptr<tlaloc_triton::PjrtClient>*)>& acquire,
      std::unique_ptr<SequenceModel>* out);

  const std::string& name() const { return name_; }
  tlaloc_triton::PjrtClient* client() const { return client_.get(); }
  const std::vector<ServingEntrySpec>& entries() const { return entries_; }
  const tlaloc_triton::PjrtBuffer* weight(const std::string& name) const
  {
    return weights_.at(name).get();
  }

  int vocab() const { return vocab_; }
  int num_blocks() const { return num_blocks_; }
  int block_size() const { return block_size_; }
  int max_context() const { return max_context_; }
  int max_decode_batch() const { return max_decode_batch_; }
  int64_t max_batch_size() const { return max_batch_size_; }
  uint64_t idle_ns() const { return idle_ns_; }
  const std::string& tokens_input() const { return tokens_input_; }
  const std::string& logits_output() const { return logits_output_; }
  const std::string& start_input() const { return start_input_; }
  const std::string& end_input() const { return end_input_; }
  const std::string& corrid_input() const { return corrid_input_; }
  // Whether executions are handed the KV pools to write in place (parameter
  // "donate_kv_pools", true unless set to false).
  bool donate_pools() const { return donate_pools_; }
  // Whether a step's integer inputs (token ids, positions, block tables,
  // lengths, slots) are written into pinned host memory mapped into the GPU,
  // which the executions read in place (parameter "pack_step_inputs", true
  // unless set to false), instead of one upload per input.
  bool pack_step_inputs() const { return pack_step_inputs_; }
  // Whether the logits copy is asked for as soon as the execution is queued,
  // so that it follows the execution on the device (parameter
  // "overlap_logits_copy", true unless set to false), instead of after the
  // host has seen the execution finish.
  bool overlap_logits_copy() const { return overlap_logits_copy_; }
  // Whether the backend forms its own batches (see the top of this file).
  bool backend_batching() const { return backend_batching_; }
  // How long a batch may wait for the sequences of the previous one.
  uint64_t cohort_wait_ns() const { return cohort_wait_ns_; }
  // How long a prompt may wait for other prompts sent with it.
  uint64_t prompt_wait_ns() const { return prompt_wait_ns_; }
  // The prefix cache's grain in tokens (0: off): parameter "prefix_cache" true or
  // $TLALOC_PREFIX_CACHE=1, then one call of the largest prefill entry, where a prompt's calls
  // end; at most prefix_cache_entries (default 8) prefixes are kept.
  int prefix_grain() const;
  int prefix_entries() const { return prefix_entries_; }
  // Tokens a prompt runs per batch while other sequences decode (0: all of them): parameter
  // "prefill_budget_tokens" or $TLALOC_PREFILL_BUDGET, by default one call of the largest
  // prefill entry, so a long prompt's calls alternate with the others' steps.
  int prefill_budget() const;
  // The sequence batcher's max_queue_delay_microseconds (0 when unset).
  uint64_t queue_delay_us() const { return queue_delay_us_; }
  // KV pool state names and their type, in the order entries read them
  // (full-history and windowed pools both).
  const std::vector<SlotSpec>& pools() const { return pools_; }
  // The windowed pool class (all zero without one).
  bool windowed() const { return !windows_.empty(); }
  const std::vector<WindowClass>& windows() const { return windows_; }
  // A tlaloc-serving-v4 artifact's linear-attention state slots (0 without).
  int state_slots() const { return state_slots_; }
  // The most tokens one call may write for a sequence whose next position is
  // `start`: what the windowed ring holds (all of them without a windowed
  // pool), and no more than the largest prefill entry takes per sequence.
  int MaxTokensPerCall(int start) const;
  // The KV_PAGES output's name, or empty when config.pbtxt does not declare it.
  const std::string& pages_output() const { return pages_output_; }
  // The NEXT_TOKEN output's name (the greedy next token), or empty when config.pbtxt does not declare it.
  const std::string& next_token_output() const { return next_token_output_; }
  // A speculative (tlaloc-serving-v5) model: the drafts its MTP head makes per
  // step (0 without), and the NEXT_TOKENS output that carries the tokens a
  // request emits.
  int mtp_drafts() const { return mtp_drafts_; }
  // The draft count policy's step cost per extra draft and its row limit (model.draftPolicy).
  double draft_step_cost() const { return draft_step_cost_; }
  double draft_verify_rows() const { return draft_verify_rows_; }
  bool speculative() const { return mtp_drafts_ > 0; }
  // The draft counts of the verify entries, ascending (the last is mtp_drafts()): an artifact
  // with several verifies each batch at the count the instance chooses (DraftWidth).
  const std::vector<int>& draft_widths() const { return draft_widths_; }
  // Whether the entries take each row's sampling parameters (a SAMPLING input).
  bool sampling() const { return sampling_; }
  // Whether the entries commit the Gated DeltaNet state once per call (a STATE_COMMIT input,
  // records pools recurrentRecords<l>) instead of writing it per verified token.
  bool commits() const { return commits_; }
  // Whether every state is committed once per call (the conv states and the head's hidden state
  // too: no STATE_WRITE_SLOTS input): a speculative sequence then holds two state slots, its
  // base and its target, instead of 2 + drafts.
  bool commits_all() const { return commits_ && !write_slots_; }
  // Whether the entries take each verify row's per-token state write slots (STATE_WRITE_SLOTS).
  bool write_slots() const { return write_slots_; }
  const std::string& next_tokens_output() const { return next_tokens_output_; }
  // model_transaction_policy.decoupled: a generation (request parameter max_tokens) is answered once per step.
  bool decoupled() const { return decoupled_; }

  // The cheapest decode entry with batch >= `batch` and context >= `context`
  // (of a speculative model: one that checks `drafts` drafts, 0 for mtp_drafts()),
  // or nullptr.
  const ServingEntrySpec* Decode(int batch, int context, int drafts = 0) const;
  // The cheapest prefill entry with batch >= `batch`, context >= `context`
  // and at least `tokens` tokens per sequence, or nullptr.
  const ServingEntrySpec* Prefill(int batch, int context, int tokens) const;
  // Prefill's entry for these rows, or a packed variant of it whose packed_tokens holds the
  // `live` tokens of the call in fewer rows.
  const ServingEntrySpec* PrefillFor(int batch, int context, int tokens, int live) const;
  // The largest batch of the prefill entries of context `context` (0 if none).
  int MaxPrefillBatch(int context) const;
  // The largest batch of any prefill entry (0 without prefill entries).
  int max_prefill_batch() const { return max_prefill_batch_; }
  // Token ids the manifest refuses (model.refusedTokens), with the config key
  // naming each: a multimodal checkpoint's image and video placeholders.
  const std::map<int32_t, std::string>& refused_tokens() const { return refused_tokens_; }

 private:
  SequenceModel() = default;
  TRITONSERVER_Error* ReadConfig(triton::common::TritonJson::Value& config);
  TRITONSERVER_Error* ReadManifest(const std::string& text);
  TRITONSERVER_Error* CompileEntries();
  TRITONSERVER_Error* UploadWeights();
  std::string Where() const { return "model '" + name_ + "': "; }

  // Declared first, so that executables and buffers go before the client.
  std::shared_ptr<tlaloc_triton::PjrtClient> client_;
  std::string name_;
  std::string version_dir_;
  std::string manifest_path_;
  std::vector<ServingEntrySpec> entries_;
  std::map<std::string, std::unique_ptr<tlaloc_triton::PjrtExecutable>> executables_;
  // The weights' device memory when they are views over memory of their own (freed after
  // the views, which are declared after it).
  struct DeviceMemory {
    std::vector<void*> blocks;
    ~DeviceMemory();
  } weight_memory_;
  std::map<std::string, std::unique_ptr<tlaloc_triton::PjrtBuffer>> weights_;
  std::vector<std::pair<std::string, std::string>> weight_files_;  // slot name, path
  std::vector<SlotSpec> weight_slots_;
  std::vector<SlotSpec> pools_;
  int vocab_ = 0;
  int num_blocks_ = 0;
  std::vector<WindowClass> windows_;
  int state_slots_ = 0;
  int state_layers_ = 0;
  // LoopRes: the core layers run loop_passes_ passes; each extra pass keeps its
  // own pools. loop_state_layers_ counts the linear-attention layers in the core.
  int loop_start_ = 0;
  int loop_end_ = 0;
  int loop_passes_ = 1;
  int loop_state_layers_ = 0;
  int block_size_ = 0;
  int max_context_ = 0;
  int max_decode_batch_ = 0;
  int max_prefill_batch_ = 0;
  // The most tokens per sequence any prefill entry takes (0 without prefill).
  int max_prefill_tokens_ = 0;
  int64_t max_batch_size_ = 0;
  uint64_t idle_ns_ = 0;
  bool donate_pools_ = true;
  bool pack_step_inputs_ = true;
  bool overlap_logits_copy_ = true;
  bool backend_batching_ = true;
  uint64_t cohort_wait_ns_ = 20000000;
  uint64_t prompt_wait_ns_ = 2000000;
  int prefill_budget_ = 0;
  bool prefill_budget_set_ = false;
  bool prefix_cache_ = false;
  int prefix_entries_ = 8;
  uint64_t queue_delay_us_ = 0;
  std::string tokens_input_, logits_output_, start_input_, end_input_, corrid_input_;
  std::string pages_output_;
  std::string next_token_output_;
  std::string next_tokens_output_;
  bool decoupled_ = false;
  int mtp_drafts_ = 0;
  // Measured for an MTP head on Qwen3.6-35B-A3B; a manifest's model.draftPolicy replaces them.
  double draft_step_cost_ = 0.1;
  double draft_verify_rows_ = 12;
  std::vector<int> draft_widths_;
  bool sampling_ = false;
  bool commits_ = false;
  bool write_slots_ = false;  // the entries take STATE_WRITE_SLOTS
  // model.cudaKernels: the entries call libtlaloc_kernels.so.
  bool cuda_kernels_ = false;
  std::map<int32_t, std::string> refused_tokens_;
};

// The KV pages of one model instance, of one pool class. Page 0 is never
// handed out: it is the page padding rows of a batch point their block tables
// at.
class PagePool {
 public:
  explicit PagePool(int num_blocks);
  int free_count() const { return static_cast<int>(free_.size()); }
  const std::set<int>& free_pages() const { return free_; }
  int capacity() const { return capacity_; }
  // Takes `n` pages (lowest first); false, and nothing taken, if fewer are free.
  bool Take(int n, std::vector<int>* pages);
  // Returns pages; a shared page (Share) is freed only by its last holder.
  void Give(const std::vector<int>& pages);
  // One more holder of each of `pages` (a cached prefix, or a sequence that starts from one).
  void Share(const std::vector<int>& pages);

 private:
  int capacity_ = 0;
  std::set<int> free_;
  std::map<int, int> refs_;  // page -> holders besides the first
};

struct SequenceState {
  std::vector<int> pages;
  // Each window class's pages: logical block b is on rings[c][b % ring_pages].
  std::vector<std::vector<int>> rings;
  int length = 0;  // tokens whose KV is in the pool
  int state_slot = -1;  // the linear-attention state slot it reads, or -1
  // Speculative: the slots the sequence holds (2 + drafts, or 2 with Model::commits_all;
  // state_slot is one of them), the token emitted last and not yet run through the model,
  // and the MTP head's drafts after it (empty until a call has made them).
  std::vector<int> spec_slots;
  // With Model::commits: the slot holding the delta rule's state (base; with commits_all every
  // state's, and state_slot is it), the one the next verify step writes its starting state to
  // (target), and how many of the base's records (the last verify step's accepted tokens) the
  // next call applies first.
  int commit_base = -1, commit_target = -1, commit_count = 0;
  int32_t pending = -1;
  std::vector<int32_t> drafts;
  // The head's acceptance by draft position, exponentially weighted over the sequence's verify
  // steps that checked draft i (its earlier drafts accepted): how often checked, how often accepted.
  static constexpr int kMaxDraftPositions = 16;
  double draft_tries[kMaxDraftPositions] = {};
  double draft_hits[kMaxDraftPositions] = {};
  uint64_t last_ns = 0;
  // The tokens whose KV is in pages[0 ..], while the sequence holds only prompt tokens (the
  // prefix cache's key); cleared, and kept no longer, once it decodes.
  std::vector<int32_t> history;
  bool history_ok = true;
};

class SequenceInstance {
 public:
  static TRITONSERVER_Error* Create(
      const SequenceModel* model, const std::string& name,
      TRITONBACKEND_ModelInstance* instance, std::unique_ptr<SequenceInstance>* out);

  ~SequenceInstance();
  // Called by Triton. With backend batching the requests are queued for the
  // instance's thread and this returns at once; otherwise they run here.
  void ProcessRequests(TRITONBACKEND_Request** requests, uint32_t count);

 private:
  struct Work;
  // Where each integer input of an entry sits in the step staging memory,
  // and the PJRT views over those places, made on the entry's first run.
  struct StepLayout {
    std::vector<size_t> offset;  // per entry input; kNotStaged for the others
    size_t bytes = 0;
    std::vector<std::unique_ptr<tlaloc_triton::PjrtBuffer>> views;
  };
  // Host time of the runs of one entry, in microseconds, per part of a run.
  struct StepClock {
    std::vector<uint64_t> inputs, launch, wait, after;
  };
  SequenceInstance(const SequenceModel* model, const std::string& name,
                   TRITONBACKEND_ModelInstance* instance);
  // Creates the response and reads the request (no instance state).
  void Intake(TRITONBACKEND_Request* request, uint64_t arrival, Work* w);
  // Runs one batch: admits, prefills, decodes, responds and releases.
  void RunBatch(const std::vector<Work*>& works, uint64_t exec_start);
  // The instance's batching thread (backend_batching).
  void Loop();
  TRITONSERVER_Error* Parse(Work* w);
  TRITONSERVER_Error* Admit(Work* w);
  // Runs the requests of several tokens of one batch (each work's error is
  // set in the work). In rounds: each round takes from every request the
  // next call's worth of tokens, at most MaxTokensPerCall, and runs the
  // calls that fall in one prefill context bucket together, as many per call
  // as the largest prefill batch of that context, each group through the
  // smallest prefill entry covering it. A call no prefill entry covers runs
  // as one decode step per token.
  // budget: tokens per prompt this batch (0: all of them).
  void RunPrompts(const std::vector<Work*>& works, uint64_t* compute_start, uint64_t* compute_end,
                  const std::function<void()>& note, int budget = 0);
  // Frees, least recently active first, sequences Triton has ended for being
  // idle (see the definition) until `need` pages and `need_ring` windowed
  // pages are free or no such sequence is left. `for_id` is the sequence
  // that needs them (for the log).
  void Reclaim(uint64_t now, int need, const std::vector<int>& need_ring, uint64_t for_id, int need_state = 0);
  // The idle time after which the backend may free a sequence (the rule in
  // Reclaim's definition), and a description of the sequences holding pages,
  // most pages first, for a refusal.
  uint64_t ReclaimLimit() const;
  std::string Holders(uint64_t now, uint64_t except) const;
  void Free(uint64_t corrid, const char* why);
  // Whether Triton cancelled the request (its client closed the stream or cancelled the call).
  bool Cancelled(const Work& w) const;
  // Runs `entry` on the given works (one row each, `tokens` of each placed in
  // its row), stores the state results and each work's logits row.
  // A verify step of generations that continue is chained: before it is
  // awaited, the step after it is issued with its chained inputs (see Chain),
  // and the next Run of the same rows takes that execution's results.
  TRITONSERVER_Error* Run(const ServingEntrySpec& entry, const std::vector<Work*>& rows,
                          uint64_t* compute_start, uint64_t* compute_end);
  // A verify step issued before the host has seen the step before it: the
  // rows' sequences, the entry, the state write slots of each row (set once
  // the step before it is read), the inputs it reads (the step before's
  // chained outputs and the block tables) and its results.
  struct Chained {
    const ServingEntrySpec* entry = nullptr;
    std::vector<uint64_t> ids;
    std::vector<std::vector<int>> writes;
    std::vector<std::unique_ptr<tlaloc_triton::PjrtBuffer>> inputs;
    std::vector<int32_t> tables;
    std::vector<int32_t> sampling;  // the rows' SAMPLING input
    std::vector<int> covered;  // the positions each row's tables reach
    std::unique_ptr<tlaloc_triton::PjrtResults> results;
  };
  // Issues the verify step after the one whose `results` are given (not yet
  // awaited) for `rows`, when they are generations that each continue past
  // it whatever it emits, nothing else waits, and pages and an entry cover the
  // step; takes the step's pool outputs, then sets state_ to the new
  // execution's. The step's pools are in `results`, or in state_ when
  // `pools_in_state` (the step was itself chained). Null when it does not
  // chain (the pools are then left where they are).
  // `covered`: the positions each row's tables in this step reach.
  std::unique_ptr<Chained> Chain(const ServingEntrySpec& e, const std::vector<Work*>& rows,
                                 const std::vector<int>& covered, tlaloc_triton::PjrtResults* results,
                                 bool pools_in_state, std::string* err);
  TRITONSERVER_Error* Respond(Work* w);
  // The drafts the next verify step of `rows` checks, one of the model's draft_widths():
  // $TLALOC_DRAFT_WIDTH (a count, or cycle), else the count with the most tokens per unit of
  // step time over the rows' acceptance (see the definition).
  int DraftWidth(const std::vector<Work*>& rows) const;
  // Uploads zeroed KV pools (replacing any) and records their device
  // addresses; `bytes` is their total size.
  std::string ZeroPools(uint64_t* bytes);
  // Allocates the step staging memory (mapped pinned host memory) when the model packs
  // step inputs; empty on success.
  std::string AllocateStaging();
  // The staging layout of `e`, made (with its views) on first use.
  std::string Layout(const ServingEntrySpec& e, StepLayout** out);
  // Records one run's host time; logs medians over each 100 runs of an entry.
  void Clock(const ServingEntrySpec& e, uint64_t t0, uint64_t t1, uint64_t t2, uint64_t t3, uint64_t t4);
  // After a run of `e`: whether every KV pool output is at the device address
  // its pool had before the run (written in place, not copied). Logged for
  // the first run of each entry and summed over the first 100 runs; later
  // runs are not checked.
  void CheckInPlace(const ServingEntrySpec& e);

  const SequenceModel* model_;
  std::string name_;
  TRITONBACKEND_ModelInstance* instance_;
  PagePool pool_;
  std::vector<PagePool> window_pools_;  // one per window class
  std::set<int> free_states_;  // linear-attention state slots not held by a sequence
  std::unordered_map<uint64_t, SequenceState> sequences_;
  std::set<uint64_t> batch_;  // correlation IDs with a request in the batch being run
  uint64_t max_exec_ns_ = 0;  // the longest ProcessRequests call so far
  std::map<std::string, std::unique_ptr<tlaloc_triton::PjrtBuffer>> state_;
  uint64_t pool_bytes_ = 0;
  // Device address of each KV pool before the next run (empty when the
  // plugin cannot report addresses).
  std::map<std::string, const void*> pool_address_;
  uint64_t runs_ = 0;
  uint64_t in_place_runs_ = 0;
  std::set<std::string> reported_;  // entries whose first run was logged
  std::set<std::string> batched_reported_;  // "<prefill entry>/<prompts>" whose first run was logged
  // Set when a failed execution took the donated pools with it: every
  // sequence's KV state is gone. The rest of the batch is refused, then all
  // sequences are freed and the pools zeroed again.
  bool pools_lost_ = false;
  // Step staging (pack_step_inputs): `staging_bytes_` of pinned host memory
  // and its device address; null when inputs are uploaded one by one.
  void* host_staging_ = nullptr;
  void* device_staging_ = nullptr;
  size_t staging_bytes_ = 0;
  std::map<std::string, StepLayout> layouts_;
  std::map<std::string, StepClock> clocks_;
  std::set<std::string> clock_reported_;  // entries whose first 100 runs were logged
  // The chained step in flight, if any, and how many steps were chained or
  // issued and then dropped (the rows changed).
  std::unique_ptr<Chained> chained_;
  // The acceptance by draft position over every sequence's recent steps (DraftWidth's prior).
  double all_tries_[SequenceState::kMaxDraftPositions] = {};
  double all_hits_[SequenceState::kMaxDraftPositions] = {};
  // Verify steps issued (chained or not), the draft count of the last, and steps per count.
  uint64_t verify_steps_ = 0;
  int last_width_ = 0;
  std::map<int, uint64_t> width_steps_;
  uint64_t width_changes_ = 0;
  uint64_t chained_steps_ = 0;
  uint64_t dropped_chains_ = 0;
  // Chained steps taken by some of their rows (the others' generations had ended).
  uint64_t partial_chains_ = 0;
  // Prompts left with tokens by a batch's budget (they run on in the next one).
  uint64_t partial_prompts_ = 0;
  // Prefill calls run by a packed entry.
  uint64_t packed_calls_ = 0;
  // The prefix cache: a prompt's first `tokens` (a multiple of the grain), the pages holding
  // their KV (shared with the sequences that start from it) and, with linear-attention state,
  // a state slot holding the state after them.
  struct PrefixEntry {
    std::vector<int32_t> tokens;
    std::vector<int> pages;
    int slot = -1;
    uint64_t last_ns = 0;
    bool pinned = false;  // a sequence is starting from it: not evicted until its state is copied
  };
  std::list<PrefixEntry> prefixes_;
  uint64_t prefix_hits_ = 0, prefix_snapshots_ = 0, unaligned_snapshots_ = 0, unaligned_hits_ = 0;
  // New prompts held back one batch for another prompt's prefix (see the batch loop).
  uint64_t deferred_prompts_ = 0;
  // Requests that took longer than max_sequence_idle_microseconds (Triton ended their sequences).
  uint64_t outlived_requests_ = 0;
  // Generations a client cancelled (it closed its stream): they stop at the next step.
  uint64_t cancelled_requests_ = 0;
  void* copy_stream_ = nullptr;  // cudaStream_t for state-slot copies
  uint64_t poisoned_steps_ = 0;
  // Copies state slot `src` to `dst` in every state pool (device to device, waited for); the
  // delta rule's pools (with Model::commits) from `src_recurrent` when that is >= 0.
  std::string CopyStateSlot(int src, int dst, int src_recurrent = -1);
  // $TLALOC_POISON=1 (a check, slow): before a step with none in flight, the free state slots
  // and each sequence's slots other than the ones it reads are set to NaN, and the free KV
  // pages to a large finite value.
  std::string Poison();
  // After a prefill call of `w`: registers `seq`'s first seq.length tokens when that is a
  // multiple of the grain, the end of w's prompt or one of its checkpoints (a snapshot of its
  // state slot, its whole pages shared and a partly filled last page copied).
  void Snapshot(SequenceState& seq, const Work& w);
  // Drops a prefix: the least recently used of those no other extends, else the least
  // recently used; false when there is none.
  bool EvictPrefix();
  // Copies page src of every KV pool to page dst.
  std::string CopyPage(int src, int dst);
  // Backend batching: requests Triton handed over, not yet run (guarded by
  // mu_), and the sequences of the last batch that ran.
  std::mutex mu_;
  std::condition_variable arrived_;
  std::deque<std::unique_ptr<Work>> inbox_;
  bool stopping_ = false;
  std::set<uint64_t> cohort_;
  uint64_t last_batch_end_ = 0;
  uint64_t batches_ = 0;
  uint64_t waited_batches_ = 0;   // batches that waited for their cohort
  uint64_t timed_out_batches_ = 0;  // ... and ran without all of it
  std::thread worker_;
};

}}}  // namespace triton::backend::tlaloc
