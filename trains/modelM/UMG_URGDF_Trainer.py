import os
import logging
from tqdm import tqdm
import torch
import torch.nn as nn
from torch import optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from utils.functions import dict_to_str
from utils.metricsTop import MetricsTop

"""Two-stage trainer for UMG-URGDF."""

logger = logging.getLogger('MSA')


class UMG_URGDF_Trainer():
    """Stage trainer shared by stage1/stage2; protocol differences come from args."""
    def __init__(self, args):
        self.args = args
        self.criterion = nn.L1Loss() if args.train_mode == 'regression' else nn.CrossEntropyLoss()
        self.metrics = MetricsTop(args.train_mode).getMetics(args.datasetName)

    def _build_optimizer(self, model):
        """Build optimizer with historical BERT/non-BERT parameter grouping."""
        if self.args.use_bert_finetune:
            bert_no_decay = ['bias', 'LayerNorm.bias', 'LayerNorm.weight']
            bert_params = list(model.Model.text_model.named_parameters())
            bert_params_decay = [p for n, p in bert_params if not any(nd in n for nd in bert_no_decay)]
            bert_params_no_decay = [p for n, p in bert_params if any(nd in n for nd in bert_no_decay)]
            model_params_other = [p for n, p in list(model.named_parameters()) if 'text_model' not in n]
            grouped = [
                {'params': bert_params_decay, 'weight_decay': self.args.weight_decay_bert, 'lr': self.args.learning_rate_bert},
                {'params': bert_params_no_decay, 'weight_decay': 0.0, 'lr': self.args.learning_rate_bert},
                {'params': model_params_other, 'weight_decay': self.args.weight_decay_other, 'lr': self.args.learning_rate_other},
            ]
            return optim.Adam(grouped)
        return optim.Adam(model.parameters(), lr=self.args.learning_rate_other, weight_decay=self.args.weight_decay_other)

    def _lambda_decorr(self, epoch):
        """Warm up decorrelation weight exactly as configured by current protocol."""
        max_lambda = float(getattr(self.args, 'lambda_decorr_max', 0.0))
        warmup = int(getattr(self.args, 'lambda_decorr_warmup', 1))
        if max_lambda <= 0:
            return 0.0
        if warmup <= 1:
            return max_lambda
        ratio = min(1.0, float(epoch) / float(warmup))
        return max_lambda * ratio

    def _unpack_batch(self, batch_data):
        """Unpack one batch into model inputs while preserving existing tensor layout."""
        text = batch_data['text'].to(self.args.device)
        text_m = batch_data['text_m'].to(self.args.device)
        text_keep_mask = batch_data['text_missing_mask'].to(self.args.device)

        audio = batch_data['audio'].to(self.args.device)
        audio_m = batch_data['audio_m'].to(self.args.device)
        audio_mask = batch_data['audio_mask'].to(self.args.device)
        audio_keep_mask = batch_data['audio_missing_mask'].to(self.args.device)

        vision = batch_data['vision'].to(self.args.device)
        vision_m = batch_data['vision_m'].to(self.args.device)
        vision_mask = batch_data['vision_mask'].to(self.args.device)
        vision_keep_mask = batch_data['vision_missing_mask'].to(self.args.device)

        labels = batch_data['labels']['M'].to(self.args.device)
        if self.args.train_mode == 'classification':
            labels = labels.view(-1).long()
        else:
            labels = labels.view(-1, 1)

        return (
            (text, text_m, text_keep_mask),
            (audio, audio_m, audio_mask, audio_keep_mask),
            (vision, vision_m, vision_mask, vision_keep_mask),
            labels,
        )

    @staticmethod
    def _refresh_train_missing(dataloader, epoch):
        """
        Refresh train split missing masks at epoch boundary when dataset supports it.

        Valid/test are intentionally untouched to preserve fixed evaluation masks.
        """
        train_loader = dataloader.get('train', None)
        train_dataset = getattr(train_loader, 'dataset', None) if train_loader is not None else None
        if train_dataset is None:
            return

        set_epoch = getattr(train_dataset, 'set_epoch', None)
        if callable(set_epoch):
            set_epoch(epoch)
            return

        refresh_missing = getattr(train_dataset, 'refresh_missing', None)
        if callable(refresh_missing):
            refresh_missing(epoch=epoch)

    def do_train(self, model, dataloader):
        """Training loop with early-stop/checkpoint behavior unchanged."""
        optimizer = self._build_optimizer(model)
        scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.1, verbose=True, patience=self.args.patience)

        epochs, best_epoch = 0, 0

        # Default selection behavior stays unchanged.
        select_metric = self.args.KeyEval
        # Only for SIMS + UNC + stage2, select best checkpoint by PredLoss.
        # This conditional form avoids affecting MOSI or other variants/stages.
        if (
            str(self.args.datasetName).lower() == 'sims'
            and str(getattr(self.args, 'ur_variant', '')).lower() == 'unc'
            and str(getattr(self.args, 'stage_tag', '')) == 'stage2'
        ):
            select_metric = 'PredLoss'

        # SIMS modality-subset-only tuning, does not affect MOSI or SIMS missing-rate.
        # This uses validation metrics only and never reads the test set for checkpoint selection.
        subset_metric = getattr(self.args, 'sims_subset_key_eval', None)
        if (
            str(self.args.datasetName).lower() == 'sims'
            and str(getattr(self.args, 'exp_type', 'missing_rate')) == 'modality_subset'
            and str(getattr(self.args, 'stage_tag', '')) == 'stage2'
            and subset_metric is not None
        ):
            subset_metric = str(subset_metric)
            if subset_metric not in {'Loss', 'PredLoss', 'F1', 'Acc_2'}:
                raise ValueError(f'Unsupported sims_subset_key_eval: {subset_metric}')
            select_metric = subset_metric

        best_valid = 1e8 if select_metric in ['Loss', 'PredLoss', 'MAE'] else 0
        min_mode = select_metric in ['Loss', 'PredLoss', 'MAE']
        accum_steps = max(1, int(getattr(self.args, 'update_epochs', 1)))

        logger.info(f'Checkpoint selection metric: {select_metric}')

        while True:
            epochs += 1
            # Current stage's decorrelation weight schedule.
            cur_lambda = self._lambda_decorr(epochs)
            self._refresh_train_missing(dataloader, epochs)
            model.train()
            optimizer.zero_grad()

            y_pred, y_true = [], []
            total_meter = pred_meter = gen_meter = decor_meter = rel_align_meter = 0.0

            with tqdm(dataloader['train']) as td:
                for step, batch_data in enumerate(td, start=1):
                    text, audio, vision, labels = self._unpack_batch(batch_data)
                    outputs = model(text, audio, vision)
                    if isinstance(outputs, tuple) and len(outputs) == 4:
                        prediction, gen_loss, decor_loss, rel_align_loss = outputs
                    else:
                        prediction, gen_loss, decor_loss = outputs
                        rel_align_loss = prediction.new_zeros(())

                    pred_loss = self.criterion(prediction, labels)
                    # Total objective composition kept unchanged for compatibility.
                    total_loss = pred_loss + gen_loss + cur_lambda * decor_loss + rel_align_loss

                    (total_loss / accum_steps).backward()

                    if step % accum_steps == 0 or step == len(dataloader['train']):
                        if self.args.grad_clip != -1.0:
                            nn.utils.clip_grad_value_(
                                [p for p in model.parameters() if p.requires_grad],
                                self.args.grad_clip
                            )
                        optimizer.step()
                        optimizer.zero_grad()

                    total_meter += total_loss.item()
                    pred_meter += pred_loss.item()
                    gen_meter += gen_loss.item()
                    decor_meter += float(decor_loss.item()) if torch.is_tensor(decor_loss) else float(decor_loss)
                    rel_align_meter += float(rel_align_loss.item()) if torch.is_tensor(rel_align_loss) else float(rel_align_loss)

                    y_pred.append(prediction.detach().cpu())
                    y_true.append(labels.detach().cpu())

            total_meter /= len(dataloader['train'])
            pred_meter /= len(dataloader['train'])
            gen_meter /= len(dataloader['train'])
            decor_meter /= len(dataloader['train'])
            rel_align_meter /= len(dataloader['train'])

            pred, true = torch.cat(y_pred), torch.cat(y_true)
            train_results = self.metrics(pred, true)
            aux_train = getattr(model.Model, 'latest_aux', {}) if hasattr(model, 'Model') else {}
            logger.info(
                "TRAIN-(%s) (%d/%d/%d)>> loss: %.4f(pred: %.4f; gen: %.4f; decor: %.4f; rel_align: %.4f; lambda: %.4f) %s | rel=(%.4f, %.4f, %.4f) unc=(%.4f, %.4f, %.4f)"
                % (
                    self.args.modelName,
                    epochs - best_epoch, epochs, self.args.cur_time,
                    total_meter, pred_meter, gen_meter, decor_meter, rel_align_meter, cur_lambda,
                    dict_to_str(train_results),
                    float(aux_train.get('RelText', 0.0)),
                    float(aux_train.get('RelAudio', 0.0)),
                    float(aux_train.get('RelVision', 0.0)),
                    float(aux_train.get('UncText', 0.0)),
                    float(aux_train.get('UncAudio', 0.0)),
                    float(aux_train.get('UncVision', 0.0)),
                )
            )

            val_results = self.do_test(model, dataloader['valid'], mode='VAL', epoch=epochs)
            cur_valid = val_results[select_metric]
            scheduler.step(val_results['Loss'])

            is_better = cur_valid <= (best_valid - 1e-6) if min_mode else cur_valid >= (best_valid + 1e-6)
            if is_better:
                best_valid, best_epoch = cur_valid, epochs
                torch.save(model.cpu().state_dict(), self.args.model_save_path)
                model.to(self.args.device)

            if epochs - best_epoch >= self.args.early_stop:
                return

    def do_test(self, model, dataloader, mode='VAL', epoch=None):
        """Evaluation loop used by validation and test with unchanged metric pipeline."""
        model.eval()
        y_pred, y_true = [], []
        total_meter = pred_meter = gen_meter = decor_meter = rel_align_meter = 0.0
        cur_lambda = self._lambda_decorr(epoch if epoch is not None else getattr(self.args, 'lambda_decorr_warmup', 1))

        with torch.no_grad():
            with tqdm(dataloader) as td:
                for batch_data in td:
                    text, audio, vision, labels = self._unpack_batch(batch_data)
                    outputs = model(text, audio, vision)
                    if isinstance(outputs, tuple) and len(outputs) == 4:
                        outputs, gen_loss, decor_loss, rel_align_loss = outputs
                    else:
                        outputs, gen_loss, decor_loss = outputs
                        rel_align_loss = outputs.new_zeros(())
                    pred_loss = self.criterion(outputs, labels)
                    total_loss = pred_loss + gen_loss + cur_lambda * decor_loss + rel_align_loss

                    total_meter += total_loss.item()
                    pred_meter += pred_loss.item()
                    gen_meter += gen_loss.item()
                    decor_meter += float(decor_loss.item()) if torch.is_tensor(decor_loss) else float(decor_loss)
                    rel_align_meter += float(rel_align_loss.item()) if torch.is_tensor(rel_align_loss) else float(rel_align_loss)

                    y_pred.append(outputs.cpu())
                    y_true.append(labels.cpu())

        total_meter /= len(dataloader)
        pred_meter /= len(dataloader)
        gen_meter /= len(dataloader)
        decor_meter /= len(dataloader)
        rel_align_meter /= len(dataloader)

        pred, true = torch.cat(y_pred), torch.cat(y_true)
        eval_results = self.metrics(pred, true)
        eval_results['Loss'] = round(total_meter, 4)
        eval_results['PredLoss'] = round(pred_meter, 4)
        eval_results['GenLoss'] = round(gen_meter, 4)
        eval_results['DecorLoss'] = round(decor_meter, 4)
        eval_results['RelAlignLoss'] = round(rel_align_meter, 4)

        aux_eval = getattr(model.Model, 'latest_aux', {}) if hasattr(model, 'Model') else {}
        logger.info("%s-(%s) >> %s | rel=(%.4f, %.4f, %.4f) unc=(%.4f, %.4f, %.4f)" % (
            mode, self.args.modelName, dict_to_str(eval_results),
            float(aux_eval.get('RelText', 0.0)),
            float(aux_eval.get('RelAudio', 0.0)),
            float(aux_eval.get('RelVision', 0.0)),
            float(aux_eval.get('UncText', 0.0)),
            float(aux_eval.get('UncAudio', 0.0)),
            float(aux_eval.get('UncVision', 0.0)),
        ))
        return eval_results


# Backward-compatible trainer alias: keep legacy class name available.
