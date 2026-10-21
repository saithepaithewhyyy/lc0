/*
  This file is part of Leela Chess Zero.
  Copyright (C) 2026 The LCZero Authors

  Leela Chess is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  Leela Chess is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with Leela Chess.  If not, see <http://www.gnu.org/licenses/>.

  Additional permission under GNU GPL version 3 section 7

  If you modify this Program, or any covered work, by linking or
  combining it with NVIDIA Corporation's libraries from the NVIDIA CUDA
  Toolkit and the NVIDIA CUDA Deep Neural Network library (or a
  modified version of those libraries), containing parts covered by the
  terms of the respective license agreement, the licensors of this
  Program grant you additional permission to convey the resulting work.
*/

#pragma once

#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "chess/board.h"
#include "chess/uciloop.h"
#include "engine.h"
#include "neural/shared_params.h"
#include "search/register.h"
#include "utils/optionsparser.h"
#include "python/weights.h"
#include "utils/exception.h"

namespace lczero {
namespace python {

struct SearchInfo {
  std::optional<int> depth, seldepth, nps, hashfull, tb_hits, multipv,
      moves_left;
  std::optional<int64_t> nodes, time_ms;
  std::optional<int> score;
  std::optional<int> mate;
  std::optional<std::vector<int>> wdl;
  std::vector<std::string> pv;
};

struct Limits {
  std::optional<int> nodes, depth, mate, movestogo;
  std::optional<int64_t> movetime, wtime, btime, winc, binc;
  std::vector<std::string> searchmoves;
  bool infinite = false;

  GoParams ToGoParams() const {
    GoParams p;
    p.nodes = nodes;
    p.depth = depth;
    p.mate = mate;
    p.movestogo = movestogo;
    p.movetime = movetime;
    p.wtime = wtime;
    p.btime = btime;
    p.winc = winc;
    p.binc = binc;
    p.searchmoves = searchmoves;
    p.infinite = infinite;
    return p;
  }
};

class SearchResult {
 public:
  const std::string& bestmove() const { 
    return bestmove_;
  }

  std::optional<std::string> ponder() const {
    if (ponder_.empty()) return std::nullopt;
    return ponder_;
  }
  const std::vector<SearchInfo>& info() const { 
    return info_; 
  }

  SearchResult(std::string bestmove, std::string ponder,
               std::vector<SearchInfo> info)
      : bestmove_(std::move(bestmove)),
        ponder_(std::move(ponder)),
        info_(std::move(info)) {}

 private:
  std::string bestmove_;
  std::string ponder_;
  std::vector<SearchInfo> info_;
};

namespace internal {
class CollectingResponder : public UciResponder {
 public:
  void Reset() {
    std::lock_guard<std::mutex> l(m_);
    bestmove_.clear();
    ponder_.clear();
    infos_.clear();
  }
  void OutputBestMove(BestMoveInfo* info) override {
    std::lock_guard<std::mutex> l(m_);
    bestmove_ = info->bestmove.ToString(false);
    if (!info->ponder.is_null()) ponder_ = info->ponder.ToString(false);
  }

  void OutputThinkingInfo(std::vector<ThinkingInfo>* infos) override {
    std::vector<SearchInfo> converted;
    for (const auto& t : *infos) {
      const bool has_data = t.depth >= 0 || t.nodes >= 0 || t.score ||
                            t.mate || t.wdl || !t.pv.empty();
      if (!has_data) continue;
      SearchInfo i;
      i.depth = t.depth;
      i.seldepth = t.seldepth;
      i.nps = t.nps;
      i.hashfull = t.hashfull;
      i.tb_hits = t.tb_hits;
      i.multipv = t.multipv;
      i.moves_left = t.moves_left;
      if (t.nodes >= 0) i.nodes = t.nodes;
      if (t.time >= 0) i.time_ms = t.time;
      i.score = t.score;
      i.mate = t.mate;
      if (t.wdl) i.wdl = std::vector<int>{t.wdl->w, t.wdl->d, t.wdl->l};
      for (const auto& m : t.pv) i.pv.push_back(m.ToString(false));
      converted.push_back(std::move(i));
    }
    if (converted.empty()) return;
    std::lock_guard<std::mutex> l(m_);
    infos_ = std::move(converted);
  }

  SearchResult Result() {
    std::lock_guard<std::mutex> l(m_);
    return SearchResult(bestmove_, ponder_, infos_);
  }

 private:
  std::mutex m_;
  std::string bestmove_, ponder_;
  std::vector<SearchInfo> infos_;
};

}  // namespace internal

class Search {
 public:
  Search(const std::optional<std::string>& weights,
         const std::optional<std::string>& backend,
         const std::string& algorithm) {
    SearchFactory* factory = SearchManager::Get()->GetFactoryByName(algorithm);
    Engine::PopulateOptions(&parser_);
    factory->PopulateParams(&parser_);
    SharedBackendParams::Populate(&parser_);

    OptionsDict* options = parser_.GetMutableOptions();
    if (weights)
      options->Set<std::string>(SharedBackendParams::kWeightsId, *weights);
    if (backend)
      options->Set<std::string>(SharedBackendParams::kBackendId, *backend);

    engine_ = std::make_unique<Engine>(*factory, *options);
    engine_->RegisterUciResponder(&responder_);
  }

  SearchResult go(const std::optional<std::string>& fen,
                  const std::vector<std::string>& moves,
                  const Limits& limits) {
    responder_.Reset();
    engine_->SetPosition(fen.value_or(ChessBoard::kStartposFen), moves);
    engine_->Go(limits.ToGoParams());
    engine_->Wait();
    return responder_.Result();
  }

  SearchResult go(const GameState& gs, const Limits& limits) {
    return go(gs.startpos(), gs.move_history(), limits);
  }

  void stop() { engine_->Stop(); }
  void new_game() { engine_->NewGame(); }
  void set_option(const std::string& name, const std::string& value) {
    parser_.SetUciOption(name, value);
  }

 private:
  OptionsParser parser_;
  internal::CollectingResponder responder_;
  std::unique_ptr<Engine> engine_;
};

}  // namespace python
}  // namespace lczero