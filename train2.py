# -*- coding: utf-8 -*-
# Copyright ...
# All rights reserved.

import json
import random
import argparse
import numpy as np
import torch
from tqdm import tqdm
import os
import pickle
import sys
import re
import pathlib
import pandas as pd
import matplotlib.pyplot as plt

import src
from src.slurm import init_signal_handler, init_distributed_mode
from src.utils import bool_flag, initialize_exp
from src.model import check_model_params, build_modules
from src.envs import ENVS, build_env
from src.trainer import Trainer
from src.evaluator import Evaluator

np.seterr(all='raise')

# ===== 공정성 관련 기본 파라미터(τ/트리거) =====
DEFAULT_TAU = 0.1          # SALSA에서 흔히 쓰는 10%Q 허용 오차
ACC_TRIGGER = 0.10         # acc@τ ≥ 0.1이면 구별/복구 시도

# ==========================
# Metrics derivation + tracker
# ==========================
def _safe_float(x, default=None):
    try:
        return float(x)
    except Exception:
        return default

def derive_attack_defense_metrics(scores: dict):
    """
    scores 예시 키:
      - valid_lattice_beam_acc (0~1)
      - valid_lattice_perfect (0~1)
      - valid_lattice_bitwise_acc: "[23.3, 3.3]" 문자열일 수 있음(퍼센트)
      - toleranc=10percQ acc (옵션, % 또는 0~1)  ← 기존 호환
      - acc_tau / tau (옵션, 0~1 / 실수)        ← 새로 추가(있으면 우선 사용)
      - secret_recovered (옵션, 0/1)
      - residual_std (옵션, 실수)
    """
    out = {}
    beam = _safe_float(scores.get("valid_lattice_beam_acc", 0.0), 0.0)
    perf = _safe_float(scores.get("valid_lattice_perfect", 0.0), 0.0)

    # bitwise parsing (문자열 "[23.3, 3.3]" → 리스트)
    bw_raw = scores.get("valid_lattice_bitwise_acc", "")
    bw0 = bw1 = None
    try:
        nums = re.findall(r"[-+]?\d*\.?\d+", str(bw_raw))
        if len(nums) >= 2:
            bw0, bw1 = float(nums[0]), float(nums[1])  # 퍼센트 단위로 저장
    except Exception:
        pass

    # acc@τ 우선 처리: acc_tau / tau가 있으면 그것을 사용
    tau = _safe_float(scores.get("tau"), None)
    acc_tau = _safe_float(scores.get("acc_tau"), None)

    # 과거 키 호환: "toleranc=10percQ acc" → τ=0.1 기준 acc
    if acc_tau is None:
        acc_q10 = scores.get("toleranc=10percQ acc", None)
        if acc_q10 is not None:
            v = float(acc_q10)
            acc_tau = v / (100.0 if v > 1.0 else 1.0)
            tau = 0.1 if tau is None else tau

    # 기본값 보정
    if tau is None:
        tau = DEFAULT_TAU

    # 복구/잔차 (있으면 기록)
    secret_recovered = scores.get("secret_recovered", None)
    if isinstance(secret_recovered, (bool, int, float)):
        secret_recovered = int(secret_recovered)
    else:
        secret_recovered = None

    residual_std = _safe_float(scores.get("residual_std"), None)

    out.update({
        "attack_success_beam": beam,            # 0~1
        "defense_success_beam": 1.0 - beam,     # 0~1
        "perfect": perf,                         # 0~1
        "bitwise0_percent": bw0,                 # 0~100
        "bitwise1_percent": bw1,                 # 0~100
        "tau": tau,                              # 허용 오차 비율(예: 0.1)
        "acc_tau": acc_tau,                      # 0~1 (있을 때)
        "secret_recovered": secret_recovered,    # 0/1 (있을 때)
        "residual_std": residual_std             # 실수 (있을 때)
    })
    return out


class MetricsTracker:
    """
    에폭별 점수 + 주요 조건(파라미터) 수집 및 표/그래프 저장
    """
    def __init__(self):
        self.rows = []

    def log(self, epoch_idx, scores: dict, params_obj):
        derived = derive_attack_defense_metrics(scores)
        row = {"epoch": epoch_idx}
        row.update(derived)

        # 실험 조건(중요 파라미터만)
        for k in [
            "defense_mode", "defense_enable", "defense_I", "defense_alphas",
            "beam_size", "hamming", "N", "Q", "sigma", "operation", "exp_id",
            "enc_emb_dim", "dec_emb_dim", "n_enc_heads", "n_dec_heads",
            "enc_loops", "dec_loops", "gated"
        ]:
            if hasattr(params_obj, k):
                row[k] = getattr(params_obj, k)
        self.rows.append(row)

    def to_dataframe(self):
        if not self.rows:
            return pd.DataFrame()
        return pd.DataFrame(self.rows)

    def save_all(self, out_dir: str, prefix="defense_attack"):
        out = pathlib.Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

        df = self.to_dataframe()
        if df.empty:
            return

        # 표 저장
        csv_path = out / f"{prefix}.csv"
        md_path  = out / f"{prefix}.md"
        df.to_csv(csv_path, index=False)
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(df.to_markdown(index=False))

        # --- 시각화 1: 에폭별 곡선 (공격/방어, perfect, acc@τ, 복구여부) ---
        plt.figure()
        plt.plot(df["epoch"], df["attack_success_beam"], label="Attack success (beam)")
        plt.plot(df["epoch"], df["defense_success_beam"], label="Defense success (1 - beam)")
        if "perfect" in df.columns:
            plt.plot(df["epoch"], df["perfect"], label="Perfect")
        if "acc_tau" in df.columns and df["acc_tau"].notna().any():
            plt.plot(df["epoch"], df["acc_tau"], label="Acc@τ")
        if "secret_recovered" in df.columns and df["secret_recovered"].notna().any():
            # 복구여부는 0/1이라 선으로 추세만 표시
            plt.plot(df["epoch"], df["secret_recovered"], label="Secret recovered (0/1)")
        plt.xlabel("Epoch")
        plt.ylabel("Rate / Indicator")
        plt.title("Attack / Defense Success over Epochs")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out / f"{prefix}_epoch_curves.png", dpi=150)
        plt.close()

        # --- 시각화 2: 마지막 에폭 비트 정확도 막대 ---
        last = df.sort_values("epoch").iloc[-1]
        labels, vals = [], []
        if last.get("bitwise0_percent") is not None:
            labels.append("Bitwise-0 %"); vals.append(last["bitwise0_percent"])
        if last.get("bitwise1_percent") is not None:
            labels.append("Bitwise-1 %"); vals.append(last["bitwise1_percent"])
        if labels:
            plt.figure()
            plt.bar(labels, vals)
            plt.title("Bitwise Accuracy (last epoch)")
            plt.tight_layout()
            plt.savefig(out / f"{prefix}_bitwise_last.png", dpi=150)
            plt.close()

        # --- 시각화 3: 공격/방어 성공률 막대 그래프 ---
        if "attack_success_beam" in df.columns and "defense_success_beam" in df.columns:
            last_attack = df["attack_success_beam"].iloc[-1]
            last_defense = df["defense_success_beam"].iloc[-1]
            plt.figure()
            plt.bar(["Attack Success", "Defense Success"], [last_attack, last_defense])
            plt.title("Attack vs Defense Success Rate (last epoch)")
            plt.ylabel("Success Rate")
            plt.tight_layout()
            plt.savefig(out / f"{prefix}_attack_defense_bar.png", dpi=150)
            plt.close()

        # --- 시각화 4: 모든 조건에 대한 그래프 (에폭별 평균) ---
        if len(df) > 1:
            plt.figure()
            plt.bar(range(len(df)), df["attack_success_beam"], label="Attack Success")
            plt.bar(range(len(df)), df["defense_success_beam"], bottom=df["attack_success_beam"], label="Defense Success")
            plt.xlabel("Epoch")
            plt.ylabel("Success Rate")
            plt.title("Attack and Defense Success Rates per Epoch")
            plt.legend()
            plt.tight_layout()
            plt.savefig(out / f"{prefix}_all_conditions_bar.png", dpi=150)
            plt.close()

        # --- 시각화 3: 잔차 표준편차 (있을 때) ---
        if "residual_std" in df.columns and df["residual_std"].notna().any():
            plt.figure()
            plt.plot(df["epoch"], df["residual_std"])
            plt.xlabel("Epoch")
            plt.ylabel("Residual Std.")
            plt.title("Residual Std over Epochs (verification)")
            plt.tight_layout()
            plt.savefig(out / f"{prefix}_residual_std.png", dpi=150)
            plt.close()


# ==========================
# Original parser from your code (+ 공정성 옵션 + plateau 옵션 추가)
# ==========================
def get_parser():
    """
    Generate a parameters parser.
    """
    parser = argparse.ArgumentParser(description="Language transfer")

    # main parameters
    parser.add_argument("--dump_path", type=str, default="", help="Experiment dump path")
    parser.add_argument("--exp_name", type=str, default="debug", help="Experiment name")
    parser.add_argument("--save_periodic", type=int, default=0, help="Save periodically (0=off)")
    parser.add_argument("--exp_id", type=str, default="", help="Experiment ID")

    # float16 / AMP
    parser.add_argument("--fp16", type=bool_flag, default=False, help="Run model with float16")
    parser.add_argument("--amp", type=int, default=-1, help="AMP level (-1 to disable)")

    # model parameters
    parser.add_argument("--enc_emb_dim", type=int, default=1024, help="Encoder emb size")
    parser.add_argument("--dec_emb_dim", type=int, default=512, help="Decoder emb size")
    parser.add_argument("--n_enc_layers", type=int, default=2, help="#Transformer layers (enc)")
    parser.add_argument("--n_dec_layers", type=int, default=2, help="#Transformer layers (dec)")
    parser.add_argument("--n_enc_heads", type=int, default=16, help="#Attention heads (enc)")
    parser.add_argument("--n_dec_heads", type=int, default=4, help="#Attention heads (dec)")
    parser.add_argument("--n_enc_hidden_layers", type=int, default=1, help="#FFN layers (enc)")
    parser.add_argument("--n_dec_hidden_layers", type=int, default=1, help="#FFN layers (dec)")
    parser.add_argument("--xav_init", type=bool_flag, default=False, help="Xavier init")
    parser.add_argument("--gelu_activation", type=bool_flag, default=False, help="GELU in FFN")
    parser.add_argument("--norm_attention", type=bool_flag, default=False, help="Norm attention")
    parser.add_argument("--dropout", type=float, default=0, help="Dropout")
    parser.add_argument("--attention_dropout", type=float, default=0, help="Attn Dropout")
    parser.add_argument("--share_inout_emb", type=bool_flag, default=False, help="Share in/out emb")
    parser.add_argument("--sinusoidal_embeddings", type=bool_flag, default=False, help="Use sinusoidal")

    # universal transformer
    parser.add_argument("--enc_loop_idx", type=int, default=1, help="Encoder shared index (-1 none)")
    parser.add_argument("--dec_loop_idx", type=int, default=1, help="Decoder shared index (-1 none)")
    parser.add_argument("--enc_loops", type=int, default=2, help="Max encoder loops")
    parser.add_argument("--dec_loops", type=int, default=8, help="Max decoder loops")
    parser.add_argument("--gated", type=bool_flag, default=True, help="Gated loop layers")
    parser.add_argument("--enc_gated", type=bool_flag, default=False, help="All enc layers gated")
    parser.add_argument("--dec_gated", type=bool_flag, default=False, help="All dec layers gated")
    parser.add_argument("--scalar_gate", type=bool_flag, default=False, help="Scalar gates")
    parser.add_argument("--enc_act", type=bool_flag, default=False, help="Encoder ACT")
    parser.add_argument("--dec_act", type=bool_flag, default=False, help="Decoder ACT")
    parser.add_argument("--act_threshold", type=float, default=0.01, help="ACT prob threshold")
    parser.add_argument("--act_ponder_coupling", type=float, default=0.05, help="Ponder loss λ")

    # training parameters
    parser.add_argument("--env_base_seed", type=int, default=0, help="Base seed (-1=timestamp)")
    parser.add_argument("--max_len", type=int, default=512, help="Max seq len")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size")
    parser.add_argument("--batch_size_eval", type=int, default=64, help="Eval batch size")
    parser.add_argument("--optimizer", type=str, default="adam_warmup,lr=0.00001,warmup_updates=8000,weight_decay=0.99",
                        help="Optimizer spec")
    parser.add_argument("--weighted_loss", type=bool_flag, default=False, help="Weight loss?")
    parser.add_argument("--clip_grad_norm", type=float, default=5, help="Grad clip (0=off)")
    parser.add_argument("--epoch_size", type=int, default=300000, help="Epoch size")
    parser.add_argument("--max_epoch", type=int, default=300000, help="Max epochs")
    parser.add_argument("--stopping_criterion", type=str, default="_valid_lattice_xe_loss,1,10",
                        help="Stopping criterion + patience")
    parser.add_argument("--validation_metrics", type=str, default="_valid_lattice_xe_loss",
                        help="Validation metrics")
    parser.add_argument("--accumulate_gradients", type=int, default=1, help="Grad accumulation")
    parser.add_argument("--num_workers", type=int, default=10, help="#CPU workers")

    # export / reload
    parser.add_argument("--export_data", type=bool_flag, default=False, help="Export & disable train")
    parser.add_argument("--reload_data", type=str, default="", help="Reload dataset from disk")
    parser.add_argument("--reload_size", type=int, default=-1, help="Reload size (-1=all)")
    parser.add_argument("--batch_load", type=bool_flag, default=False, help="Load trainset by batches")

    # environment
    parser.add_argument("--env_name", type=str, default="lattice", help="Environment name")
    ENVS[parser.parse_known_args()[0].env_name].register_args(parser)

    # tasks
    parser.add_argument("--tasks", type=str, default="lattice", help="Tasks")

    # beam search
    parser.add_argument("--beam_eval", type=bool_flag, default=True, help="Use beam eval")
    parser.add_argument("--beam_eval_train", type=int, default=0, help="#valid eqs for beam (-1 all, 0 off)")
    parser.add_argument("--beam_size", type=int, default=3, help="Beam size (1=greedy)")
    parser.add_argument("--beam_length_penalty", type=float, default=1, help="Beam length penalty")
    parser.add_argument("--beam_early_stopping", type=bool_flag, default=True, help="Beam early stop")

    # reload / checkpoints
    parser.add_argument("--reload_model", type=str, default="", help="Reload pretrained model")
    parser.add_argument("--reload_checkpoint", type=str, default="", help="Reload checkpoint")
    parser.add_argument("--freeze_embeddings", type=bool_flag, default="False", help="Freeze embeddings?")

    # evaluation
    parser.add_argument("--eval_only", type=bool_flag, default=False, help="Only eval")
    parser.add_argument("--eval_from_exp", type=str, default="", help="Eval from exp path")
    parser.add_argument("--eval_data", type=str, default="", help="Data path for eval")
    parser.add_argument("--eval_verbose", type=int, default=0, help="Verbose eval")
    parser.add_argument("--eval_verbose_print", type=bool_flag, default=False, help="Print eval details")

    # debug
    parser.add_argument("--debug_slurm", type=bool_flag, default=False, help="Debug SLURM")
    parser.add_argument("--debug", help="Enable all debug flags", action="store_true")

    # device
    parser.add_argument("--cpu", type=bool_flag, default=False, help="Run on CPU")
    parser.add_argument("--local_rank", type=int, default=-1, help="Local rank (DDP)")
    parser.add_argument("--master_port", type=int, default=-1, help="Master port")
    parser.add_argument("--windows", type=bool_flag, default=False, help="Windows (no mp for eval)")

    # --- 공정성 옵션 ---
    parser.add_argument("--force_40", type=bool_flag, default=False,
                        help="True면 max_epoch=40으로 강제. False면 사용자가 준 max_epoch 사용")
    parser.add_argument("--tau", type=float, default=DEFAULT_TAU,
                        help="허용 오차 비율(예: 0.1=10%Q)")

    # --- Plateau 조기 종료 옵션 ---
    parser.add_argument("--plateau_patience", type=int, default=10,
                        help="연속 N 에폭 동안 개선 없으면 조기 종료")
    parser.add_argument("--plateau_min_delta", type=float, default=1e-4,
                        help="개선으로 인정할 최소 증가량")
    parser.add_argument("--plateau_metric", type=str, default="auto",
                        help="plateau 기준 지표: auto | acc_tau | defense_success_beam | perfect")

    # --- 시간 예산 옵션 ---
    parser.add_argument("--time_budget_hours", type=float, default=0,
                        help="시간 예산 (시간 단위, 0=무제한)")

    parser.add_argument("--nvidia_apex", type=bool_flag, default=False, help="NVIDIA apex")

    # --- 추가: 과적합 테스트용 파라미터 ---
    parser.add_argument("--overfit_test", type=bool_flag, default=False, help="Overfit on small fixed batch for debugging")
    parser.add_argument("--overfit_batch_size", type=int, default=32, help="Batch size for overfitting test")

    return parser


def _maybe_secret_recovery(evaluator, scores, tau: float, logger):
    """
    acc@τ이 임계 이상이면 direct/distinguisher 기반 복구를 시도하고
    결과를 scores dict에 병합. evaluator에 훅이 없으면 생략.
    """
    # acc_tau 찾기(없으면 None)
    derived = derive_attack_defense_metrics(scores)
    acc_tau = derived.get("acc_tau")

    if acc_tau is not None and acc_tau >= ACC_TRIGGER:
        # try secret recovery if available
        if hasattr(evaluator, "try_secret_recovery"):
            try:
                rec = evaluator.try_secret_recovery(tau=float(tau))
                if isinstance(rec, dict):
                    scores.update(rec)  # 기대 키: secret_recovered, residual_std, acc_tau, tau 등
            except Exception as e:
                logger.warning(f"[warn] try_secret_recovery() 실패: {e}")

        # residual_std만 따로 계산 가능하면 수행
        if "residual_std" not in scores and hasattr(evaluator, "compute_residual_std"):
            try:
                rstd = evaluator.compute_residual_std()
                scores["residual_std"] = float(rstd)
            except Exception as e:
                logger.warning(f"[warn] compute_residual_std() 실패: {e}")

        # tau/acc_tau 최종 반영
        scores.setdefault("tau", float(tau))
        if acc_tau is not None:
            scores.setdefault("acc_tau", float(acc_tau))

    return scores


# ==========================
# 추가: 무의미 판단 & Plateau 점수 선택 유틸
# ==========================
def _is_meaningless_scores(scores) -> bool:
    """
    핵심 지표가 모두 결여/무의미할 경우 True.
    - acc_tau 없음
    - attack_success_beam, perfect 가 NaN/inf 또는 극소(<=1e-12)
    - bitwise 퍼센트 없음
    - secret_recovered 없음
    - residual_std 없음

    필요시 임계값 조정 가능.
    """
    d = derive_attack_defense_metrics(scores)

    def _zero_or_nan(x):
        if x is None:
            return True
        try:
            xf = float(x)
            if not np.isfinite(xf) or abs(xf) <= 1e-12:
                return True
            return False
        except Exception:
            return True

    acc_tau = d.get("acc_tau", None)
    beam    = d.get("attack_success_beam", None)
    perf    = d.get("perfect", None)
    bw0     = d.get("bitwise0_percent", None)
    bw1     = d.get("bitwise1_percent", None)
    recovered = d.get("secret_recovered", None)
    rstd    = d.get("residual_std", None)

    no_acc_tau   = (acc_tau is None) or (isinstance(acc_tau, float) and not np.isfinite(acc_tau))
    beam_bad     = _zero_or_nan(beam)
    perf_bad     = _zero_or_nan(perf)
    no_bitwise   = (bw0 is None) and (bw1 is None)
    no_recovered = (recovered is None)
    no_rstd      = (rstd is None)

    return (no_acc_tau and beam_bad and perf_bad and no_bitwise and no_recovered and no_rstd)


def _pick_plateau_score(scores, prefer="auto"):
    """
    plateau 판단에 쓸 '큰 값이 좋다' 점수 하나를 반환.
    prefer:
      - "auto": acc_tau -> (1 - attack_success_beam) -> perfect
      - "acc_tau" | "defense_success_beam" | "perfect"
    못 정하면 None 반환.
    """
    d = derive_attack_defense_metrics(scores)

    def _safe(x):
        try:
            if x is None:
                return None
            xf = float(x)
            return xf if np.isfinite(xf) else None
        except Exception:
            return None

    acc_tau = _safe(d.get("acc_tau"))
    defense = _safe(1.0 - d.get("attack_success_beam", 0.0))
    perf    = _safe(d.get("perfect"))

    if prefer == "acc_tau":
        return acc_tau
    if prefer == "defense_success_beam":
        return defense
    if prefer == "perfect":
        return perf

    # auto
    for v in (acc_tau, defense, perf):
        if v is not None:
            return v
    return None


def main(params):

    # Initialize the dump path (export-only)
    if params.export_data:
        e = '_error' if getattr(params, "error", False) else ''
        params.dump_path = params.dump_path
        params.exp_name = 'data'
        params.exp_id = f'N={params.N}_Q={params.Q}{e}/'

    # 고정 40 epoch 강제 제거 → 옵션으로 전환
    if getattr(params, "force_40", False):
        params.max_epoch = 30000000 if params.max_epoch < 40 else params.max_epoch

    # init distributed / experiment
    init_distributed_mode(params)
    logger = initialize_exp(params)
    if params.is_slurm_job:
        init_signal_handler()

    # device
    if params.cpu:
        assert not params.multi_gpu
    else:
        if not (hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()) and not torch.cuda.is_available():
            print("GPU not available, switching to CPU")
            params.cpu = True
        if not params.cpu:
            assert not params.multi_gpu
    src.utils.CUDA = not params.cpu

    # build env / modules / trainer / evaluator
    env = build_env(params)
    modules = build_modules(env, params)
    trainer = Trainer(modules, env, params)
    evaluator = Evaluator(trainer, env, params)

    # === metrics tracker 추가 ===
    tracker = MetricsTracker()

    # eval-only
    if params.eval_only:
        scores = evaluator.run_all_evals()
        # acc@τ 트리거 기반 복구 시도
        scores = _maybe_secret_recovery(evaluator, scores, tau=params.tau, logger=logger)

        for k, v in scores.items():
            try:
                logger.info("%s -> %.6f" % (k, float(v)))
            except Exception:
                logger.info("%s -> %s" % (k, str(v)))
        logger.info("__log__:%s" % json.dumps(scores))

        tracker.log(0, scores, params)
        out_dir = os.path.join(params.dump_path, params.exp_name, params.exp_id) \
                  if params.dump_path else "./viz_out"
        tracker.save_all(out_dir, prefix="defense_attack")
        return

    # ---------------------------
    # training with early stops
    # ---------------------------
    import time  # 시간 측정용
    start_time = time.time()  # 실험 시작 시간 기록
    meaningless_streak = 0                   # 연속 "무의미" 카운터
    best_plateau_score = -float("inf")       # plateau 기준 최고 점수
    no_improve_streak = 0                    # 연속 미개선 카운터

    # 안전하게 파라미터 읽기
    plateau_metric_name = getattr(params, "plateau_metric", "auto")
    plateau_min_delta  = getattr(params, "plateau_min_delta", 1e-4)
    plateau_patience   = getattr(params, "plateau_patience", 10)

    for _ in range(params.max_epoch):
        logger.info("============ Starting epoch %i ... ============" % trainer.epoch)
        trainer.n_equations = 0
        with tqdm(total=params.epoch_size, desc=f"Epoch {trainer.epoch}", unit="samples") as pbar:
            while trainer.n_equations < params.epoch_size:
                for task_id in np.random.permutation(len(params.tasks)):
                    task = params.tasks[task_id]
                    if params.export_data:
                        trainer.export_data(task)
                    else:
                        trainer.enc_dec_step(task)
                    trainer.iter()
                    pbar.update(params.batch_size)
        logger.info("============ End of epoch %i ============" % trainer.epoch)

        # evaluate
        scores = evaluator.run_all_evals()

        # acc@τ 트리거 기반 복구 시도
        scores = _maybe_secret_recovery(evaluator, scores, tau=params.tau, logger=logger)

        # print / JSON log
        if params.is_master:
            logger.info("__log__:%s" % json.dumps(scores))

        # === Plateau 점수 확인 ===
        cur_score = _pick_plateau_score(scores, prefer=plateau_metric_name)
        if cur_score is not None:
            if cur_score > best_plateau_score + plateau_min_delta:
                best_plateau_score = cur_score
                if no_improve_streak > 0:
                    logger.info(f"[PLATEAU] Improved -> streak reset (was {no_improve_streak}).")
                no_improve_streak = 0
                logger.info(f"[PLATEAU] Improved: score={cur_score:.6f} (best {best_plateau_score:.6f})")
            else:
                no_improve_streak += 1
                logger.info(f"[PLATEAU] No improvement (streak {no_improve_streak}/{plateau_patience}). "
                            f"cur={cur_score:.6f}, best={best_plateau_score:.6f}, "
                            f"Δ={cur_score - best_plateau_score:.6g}")
        else:
            logger.info("[PLATEAU] Skipped: no usable metric in this epoch.")

        # === 무의미 판정 ===
        if _is_meaningless_scores(scores):
            meaningless_streak += 1
            logger.info(f"[NOTE] Metrics considered meaningless (streak={meaningless_streak}/10).")
        else:
            if meaningless_streak > 0:
                logger.info(f"[NOTE] Meaningless-metrics streak reset (was {meaningless_streak}).")
            meaningless_streak = 0

        # 기록
        tracker.log(trainer.epoch, scores, params)

        # save / end-of-epoch housekeeping
        trainer.save_best_model(scores)
        trainer.save_periodic()

        # === 조기 종료 1: secret_recovered ===
        if scores.get('secret_recovered', False):
            logger.info("[EARLY STOP] Secret recovered successfully. Stopping.")
            break

        trainer.end_epoch(scores)

    # === 모든 에폭 종료 후: 표/그래프 저장 ===
    if params.is_master:
        out_dir = os.path.join(params.dump_path, params.exp_name, params.exp_id) \
                  if params.dump_path else "./viz_out"
        tracker.save_all(out_dir, prefix="defense_attack")
        logger.info(f"[OK] Saved metrics/plots to {out_dir}")


if __name__ == '__main__':

    # parser
    parser = get_parser()
    params = parser.parse_args()

    # LWE 모델 설정 조건부 적용
    if params.N < 100:
        params.enc_emb_dim = 1024
        params.n_enc_heads = 16
    else:
        params.enc_emb_dim = 1536
        params.n_enc_heads = 32
    params.dec_emb_dim = 512
    params.n_dec_heads = 4

    # eval-only from exp
    if params.eval_only and params.eval_from_exp != "":
        pickle_file = params.eval_from_exp + "/params.pkl"
        assert os.path.isfile(pickle_file)
        pk = pickle.load(open(pickle_file, 'rb'))
        pickled_args = pk.__dict__
        del pickled_args['exp_id']
        for p in params.__dict__:
            if p in pickled_args:
                params.__dict__[p] = pickled_args[p]

        params.eval_only = True
        params.reload_model = params.eval_from_exp + '/best-' + params.validation_metrics + '.pth'
        params.eval_size = None
        params.reload_data = params.tasks + ',' + params.eval_data + ',' + params.eval_data + ',' + params.eval_data
        params.is_slurm_job = False
        params.local_rank = -1

    # debug mode
    if params.debug:
        params.exp_name = 'debug'
        if params.exp_id == '':
            params.exp_id = 'debug_%08i' % random.randint(0, 100000000)
        params.debug_slurm = True

    # check params
    check_model_params(params)

    # run
    main(params)
