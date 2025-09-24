# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# 
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os
import io
import sys
import ast
import time
from logging import getLogger
from collections import OrderedDict
import numpy as np
import torch
from torch import nn
from torch.nn.utils import clip_grad_norm_

from .optim import get_optimizer
from .utils import to_cuda

# if torch.cuda.is_available():
has_apex = True
try:
    import apex
except:
    has_apex = False


logger = getLogger()


class Trainer(object):
    def __init__(self, modules, env, params):
        """
        Initialize trainer.
        """
        # if torch.cuda.is_available() and params.nvidia_apex is True:
        #     import apex

        # modules / params
        self.modules = modules
        self.params = params
        self.env = env

        # epoch / iteration size
        self.epoch_size = params.epoch_size
        self.total_samples = 0
        if self.epoch_size == -1:
            # 안전 fallback: 절대값으로 바꾸거나 params에서 유효값을 가져옵니다.
            self.epoch_size = params.epoch_size if params.epoch_size > 0 else 1
        # 학습 샘플 카운터 초기화
        self.n_equations = 0

        # data iterators
        self.iterators = {}

        # set parameters
        self.set_parameters()

        # float16 / distributed (no AMP)
        assert params.amp >= 1 or not params.fp16
        assert params.amp >= 0 or params.accumulate_gradients == 1
        # assert not params.multi_gpu or params.amp == -1 or params.nvidia_apex
        assert not params.nvidia_apex or has_apex
        if params.multi_gpu: # and params.amp == -1:
            logger.info("Using nn.parallel.DistributedDataParallel ...")
            for k in self.modules.keys():
                self.modules[k] = nn.parallel.DistributedDataParallel(
                    self.modules[k],
                    device_ids=[params.local_rank],
                    output_device=params.local_rank,
                    broadcast_buffers=True,
                )

        # set optimizer
        self.set_optimizer()

        # float16 / distributed (AMP)
        self.scaler = None
        if params.amp >= 0:
            self.init_amp()
        #    if params.multi_gpu:
        #        logger.info("Using apex.parallel.DistributedDataParallel ...")
        #        for k in self.modules.keys():
        #            self.modules[k] = apex.parallel.DistributedDataParallel(
        #                self.modules[k], delay_allreduce=True
        #            )

        # stopping criterion used for early stopping
        if params.stopping_criterion != "":
            split = params.stopping_criterion.split(",")
            assert (len(split) == 2 and split[1].isdigit()) or (len(split)==3 and split[1].isdigit() and split[2].isdigit())
            self.decrease_counts_max = int(split[1]) if (len(split) == 2) else int(split[2])
            self.stopping_level = int(split[1]) if len(split)==3 else -1
            if self.stopping_level > 0 and self.stopping_level < 1:
                # stopping level is expressed as decimal rather than percent
                self.stopping_level = self.stopping_level * 100
                logger.info(f'Converted stopping criterion {self.stopping_level / 100} into a percent {self.stopping_level}%')
            self.decrease_counts = 0
            if split[0][0] == "_":
                self.stopping_criterion = (split[0][1:], False)
            else:
                self.stopping_criterion = (split[0], True)
            self.best_stopping_criterion = -1e12 if self.stopping_criterion[1] else 1e12
        else:
            self.stopping_criterion = None
            self.best_stopping_criterion = None

        # Secret matching criterion -- stop if True
        self.secret_match = np.array([False]) # for _ in range(self.env.num_secrets_per_size)])
        self.secret_stop = False

        # validation metrics
        self.metrics = []
        metrics = [m for m in params.validation_metrics.split(",") if m != ""]
        for m in metrics:
            m = (m[1:], False) if m[0] == "_" else (m, True)
            self.metrics.append(m)
        self.best_metrics = {
            metric: (-1e12 if biggest else 1e12) for (metric, biggest) in self.metrics
        }
        self.best_10percQ = 0

        # training statistics
        self.epoch = 0
        self.n_iter = 0
        self.n_total_iter = 0
        self.stats = OrderedDict(
            [("processed_e", 0)]
            + [("processed_w", 0)]
            + sum(
                [[(x, []), (f"{x}-AVG-STOP-PROBS", [])] for x in env.TRAINING_TASKS], []
            )
        )
        self.last_time = time.time()

        # reload potential checkpoints
        self.reload_checkpoint()

        # file handler to export data
        if params.export_data:
            assert params.reload_data == ""
            params.export_path_prefix = []
            self.file_handler_prefix = []

            # Make separate files for train/test/valid data.
            for target in ['train', 'test', 'valid']:
                export_path_prefix = os.path.join(params.dump_path, f"{target}_data.prefix")
                file_handler_prefix = io.open(
                    export_path_prefix, mode="a", encoding="utf-8"
                )
                logger.info(
                    f"Data will be stored in prefix in: {export_path_prefix} ..."
                )
                params.export_path_prefix.append(export_path_prefix)
                self.file_handler_prefix.append(file_handler_prefix)
                
        # reload exported data
        if params.reload_data != "":
            assert params.num_workers in [0, 1]
            assert params.export_data is False
            if params.reload_data == 'lattice_default':
                base_path = f'/private/home/ewenger/lattice_ml/transformer_code/data/N={params.N}_Q={params.Q}/'
                try:
                    assert os.path.exists(base_path) # make sure you've generated the code. 
                except AssertionError:
                    logger.info('Pregenerated data not found at this path -- please generate the data and try again.')
                train_path, valid_path, test_path = base_path + 'train_data.prefix', base_path + 'valid_data.prefix', base_path + 'test_data.prefix'
                self.data_path = {'lattice': (train_path, valid_path, test_path)}  
            else:
                s = [x.split(",") for x in params.reload_data.split(";") if len(x) > 0]
                assert (
                    len(s) >= 1
                    and all(len(x) == 4 for x in s)
                    and len(s) == len(set([x[0] for x in s]))
                ) 
                self.data_path = {
                    task: (train_path, valid_path, test_path)
                    for task, train_path, valid_path, test_path in s
                }

            # Make sure all the paths exist. 
            assert all(
                all(os.path.isfile(path) for path in paths)
                for paths in self.data_path.values()
            )
            for task in self.env.TRAINING_TASKS:
                assert (task in self.data_path) == (task in params.tasks)
        else:
            self.data_path = None

        # create data loaders
        if not params.eval_only:
            if params.env_base_seed < 0:
                params.env_base_seed = np.random.randint(1_000_000_000)
            self.dataloader = {
                task: iter(self.env.create_train_iterator(task, self.data_path, params))
                for task in params.tasks
            }
            
            # overfitting test: store a fixed small batch
            if params.overfit_test:
                logger.info("Overfitting test mode: storing fixed batch...")
                self.fixed_batch = {}
                for task in params.tasks:
                    # get one batch and store it
                    batch = next(self.dataloader[task])
                    self.fixed_batch[task] = batch
                    logger.info(f"Stored batch for task {task}: {len(batch[0][0])} sequences")
                # reset dataloader to beginning
                self.dataloader = {
                    task: iter(self.env.create_train_iterator(task, self.data_path, params))
                    for task in params.tasks
                }

    def get_batch(self, task):
        """
        Get a batch for a specific task.
        """
        if hasattr(self, 'fixed_batch') and task in self.fixed_batch:
            # overfitting test: return fixed batch
            return self.fixed_batch[task]
        else:
            # normal training: get next batch from dataloader
            return next(self.dataloader[task])

    def enc_dec_step(self, task):
        """
        Encoding / decoding step.
        """
        params = self.params
        encoder, decoder = self.modules["encoder"], self.modules["decoder"]
        encoder.train()
        decoder.train()

        # batch
        (x1, len1), (x2, len2), _ = self.get_batch(task)
        if params.debug:
            print(f"DEBUG: x1.shape={x1.shape}, x1[:2] = {x1[:2] if x1.numel() > 0 else 'empty'}")  # DEBUG
            print(f"DEBUG: x2.shape={x2.shape}, x2[:5] = {x2[:5] if x2.numel() > 0 else 'empty'}")  # DEBUG
            print(f"DEBUG: len1={len1}, len2={len2}")  # DEBUG

        # target words to predict
        alen = torch.arange(len2.max(), dtype=torch.long, device=len2.device)
        pred_mask = (
            alen[:, None] < len2[None] - 1
        )  # do not predict anything given the last target word
        y = x2[1:].masked_select(pred_mask[:-1])
        if params.debug:
            print(f"DEBUG: len2={len2}, len2.max()={len2.max()}, alen.shape={alen.shape}, pred_mask.shape={pred_mask.shape}, pred_mask.sum()={pred_mask.sum()}, y.shape={y.shape}")  # DEBUG
        assert len(y) == (len2 - 1).sum().item()

        # cuda
        x1, len1, x2, len2, y = to_cuda(x1, len1, x2, len2, y)

        # forward / loss
        if params.amp == -1 or params.nvidia_apex:
            encoded = encoder("fwd", x=x1, lengths=len1, causal=False)
            decoded = decoder(
                "fwd",
                x=x2,
                lengths=len2,
                causal=True,
                src_enc=encoded.transpose(0, 1),
                src_len=len1,
            )
            _, loss = decoder(
                "predict", tensor=decoded, pred_mask=pred_mask, y=y, get_scores=False, weighted= self.params.weighted_loss, debug=params.debug  # EJW -- set as param.
            )
        else:
            with torch.cuda.amp.autocast():
                encoded = encoder("fwd", x=x1, lengths=len1, causal=False)
                decoded = decoder(
                    "fwd",
                    x=x2,
                    lengths=len2,
                    causal=True,
                    src_enc=encoded.transpose(0, 1),
                    src_len=len1,
                )
                _, loss = decoder(
                    "predict",
                    tensor=decoded,
                    pred_mask=pred_mask,
                    y=y,
                    get_scores=False,
                    weighted= self.params.weighted_loss, # default should be FALSE
                    debug=params.debug
                )
        
        self.stats[task].append(loss.item())

        # optimize
        self.optimize(loss)

        # number of processed sequences / words
        self.n_equations += params.batch_size
        self.stats["processed_e"] += len1.size(0)
        self.stats["processed_w"] += (len1 + len2 - 2).sum().item()

    def iter(self):
        """
        End of iteration.
        """
        self.n_iter += 1
        self.n_total_iter += 1
        self.print_stats()

    def set_parameters(self):
        """
        Set parameters.
        """
        self.parameters = {}
        named_params = []
        for v in self.modules.values():
            named_params.extend(
                [(k, p) for k, p in v.named_parameters() if p.requires_grad]
            )
        self.parameters["model"] = [p for k, p in named_params]
        for k, v in self.parameters.items():
            logger.info("Found %i parameters in %s." % (len(v), k))
            assert len(v) >= 1

    def set_optimizer(self):
        """
        Set optimizer.
        """
        params = self.params
        self.optimizer = get_optimizer(
            self.parameters["model"], params.optimizer
        )
        logger.info("Optimizer: %s" % type(self.optimizer))

    def init_amp(self):
        """
        Initialize AMP optimizer.
        """
        params = self.params
        assert (
            params.amp == 0
            and params.fp16 is False
            or params.amp in [1, 2, 3]
            and params.fp16 is True
        )
        mod_names = sorted(self.modules.keys())
        if params.nvidia_apex is True:
            modules, optimizer = apex.amp.initialize(
                [self.modules[k] for k in mod_names],
                self.optimizer,
                opt_level=("O%i" % params.amp),
            )
            self.modules = {k: module for k, module in zip(mod_names, modules)}
            self.optimizer = optimizer
        else:
            self.scaler = torch.cuda.amp.GradScaler()

    def optimize(self, loss):
        """
        Optimize.
        """
        # check NaN
        if (loss != loss).data.any():
            logger.error("NaN detected")
            exit()

        params = self.params

        # optimizer
        optimizer = self.optimizer

        # gradient accumulation
        if params.accumulate_gradients > 1:
            loss = loss / params.accumulate_gradients

        # backward
        if params.nvidia_apex is True:
            with apex.amp.scale_loss(loss, optimizer) as scaled_loss:
                scaled_loss.backward()
        elif params.amp >= 0:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()

        # clip gradients
        if params.clip_grad_norm > 0:
            if params.nvidia_apex is True:
                nn.utils.clip_grad_norm_(apex.amp.master_params(optimizer), params.clip_grad_norm)
            elif params.amp >= 0:
                self.scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(self.parameters["model"], params.clip_grad_norm)
            else:
                nn.utils.clip_grad_norm_(self.parameters["model"], params.clip_grad_norm)

        # optimizer step
        if (self.n_iter + 1) % params.accumulate_gradients == 0:
            if params.nvidia_apex is True:
                optimizer.step()
                optimizer.zero_grad()
            elif params.amp >= 0:
                self.scaler.step(optimizer)
                self.scaler.update()
                optimizer.zero_grad()
            else:
                optimizer.step()
                optimizer.zero_grad()

    def reload_checkpoint(self):
        """
        Reload a checkpoint if we find one.
        """
        checkpoint_path = os.path.join(self.params.dump_path, "checkpoint.pth")
        if os.path.isfile(checkpoint_path):
            logger.info(f"Reloading checkpoint from {checkpoint_path} ...")
            ckpt = torch.load(checkpoint_path, map_location="cpu")

            # reload model parameters
            for k, v in self.modules.items():
                if k in ckpt:
                    logger.info(f"Reloading {k} ...")
                    v.load_state_dict(ckpt[k])

            # reload optimizer
            if "optimizer" in ckpt:
                logger.info("Reloading optimizer ...")
                self.optimizer.load_state_dict(ckpt["optimizer"])

            # reload epoch / iteration counters
            if "epoch" in ckpt:
                self.epoch = ckpt["epoch"] + 1
            if "n_total_iter" in ckpt:
                self.n_total_iter = ckpt["n_total_iter"]

    def print_stats(self):
        """
        Print statistics.
        """
        if self.n_iter % 100 != 0:
            return

        logger.info(
            "Epoch %i - Iter %i - %.2f samples/s"
            % (
                self.epoch,
                self.n_iter,
                self.stats["processed_e"] * 1.0 / (time.time() - self.last_time),
            )
        )
        self.last_time = time.time()

    def save_best_model(self, scores):
        """
        Save the best model based on scores.
        """
        if not self.params.is_master:
            return

        # Check if this is the best model so far
        current_score = scores.get('valid_lattice_beam_acc', 0)
        if not hasattr(self, 'best_score') or current_score > self.best_score:
            self.best_score = current_score
            checkpoint_path = os.path.join(self.params.dump_path, "best-valid_lattice_xe_loss.pth")
            
            logger.info(f"Saving best model with score {current_score} to {checkpoint_path}")
            
            # Save model checkpoint
            ckpt = {
                "epoch": self.epoch,
                "n_total_iter": self.n_total_iter,
                "best_score": self.best_score,
            }
            
            # Save model parameters
            for k, v in self.modules.items():
                ckpt[k] = v.state_dict()
            
            # Save optimizer state
            if hasattr(self, 'optimizer') and self.optimizer is not None:
                ckpt["optimizer"] = self.optimizer.state_dict()
            
            torch.save(ckpt, checkpoint_path)

    def save_periodic(self):
        """
        Save the model periodically.
        """
        if not self.params.is_master:
            return

        # Save checkpoint every 10 epochs or so
        if self.epoch % 10 == 0:
            checkpoint_path = os.path.join(self.params.dump_path, "checkpoint.pth")
            
            logger.info(f"Saving periodic checkpoint at epoch {self.epoch} to {checkpoint_path}")
            
            # Save model checkpoint
            ckpt = {
                "epoch": self.epoch,
                "n_total_iter": self.n_total_iter,
            }
            
            # Save model parameters
            for k, v in self.modules.items():
                ckpt[k] = v.state_dict()
            
            # Save optimizer state
            if hasattr(self, 'optimizer') and self.optimizer is not None:
                ckpt["optimizer"] = self.optimizer.state_dict()
            
            torch.save(ckpt, checkpoint_path)

    def end_epoch(self, scores):
        """
        End of epoch housekeeping.
        """
        # Update statistics
        self.stats["epoch"] = self.epoch
        self.stats["valid_lattice_beam_acc"] = scores.get('valid_lattice_beam_acc', 0)
        
        # Reset epoch counters
        self.n_iter = 0
        self.stats["processed_e"] = 0
        self.last_time = time.time()
