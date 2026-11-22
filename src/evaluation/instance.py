import numpy as np
from copy import deepcopy
from uuid import uuid4
import multiprocessing

from src.utils.encoding import rle_decode


class InstanceEvaluator(object):

    def __init__(self, label_database, num_workers=-1, min_region_sizes=[100], ignore_label_idx=-1):
        # ignore_label_idx: value of `instance_ids_mask` for points without a (valid) instance (void)
        self.ignore_label_idx = ignore_label_idx
        
        self.ious = np.append(0.25, np.arange(0.5, 0.95, 0.05))
        self.min_region_sizes = np.array(min_region_sizes)
        
        self.label_database = label_database
        
        self.label_dict = {v["name"]: [] for v in self.label_database.values()}
        self.label_list = [v["name"] for v in self.label_database.values()]
        self.label_to_id = {v["name"]: v["label"] for v in self.label_database.values()}
        self.id_to_label = {v["label"]: v["name"] for v in self.label_database.values()}

        if num_workers == -1:
            self.num_workers = multiprocessing.cpu_count()
        else:
            self.num_workers = num_workers

    def associate_instances(self, sample):
                
        # copy empty label dicts
        gt2pred = deepcopy(self.label_dict)
        pred2gt = deepcopy(self.label_dict)

        # mask of void labels
        void_mask = sample["instance_data"].instance_ids_mask == self.ignore_label_idx

        # init gt2pred
        for gt_label_id, instance_ids in zip(sample["instance_data"].labels, sample["instance_data"].instance_ids):
            gt2pred[self.id_to_label[gt_label_id.item()]].append({
                "instance_id": instance_ids.item(),
                "label_id": gt_label_id.item(),
                "count": np.count_nonzero(sample["instance_data"].instance_ids_mask == instance_ids),
                "matched_pred": []
            })
        
        # derive pred2gt
        for idx, pred in enumerate(sample["prediction_data"]):
            
            # just to make sure
            if not pred["label"] in self.id_to_label:
                continue
            
            # resolve label id, label name, and score
            label_id = pred["label"]
            label = self.id_to_label[label_id]
            score = pred["score"]
            
            # resolve mask
            pred_mask = pred["mask"]
            # pred_mask can be np.array or rle dict
            if isinstance(pred_mask, dict):
                pred_mask = rle_decode(pred_mask)
            assert pred_mask.shape[0] == sample["instance_data"].instance_ids_mask.shape[0]
            # convert to binary
            pred_mask = np.not_equal(pred_mask, 0)
            
            # count number of points in the mask
            num = np.count_nonzero(pred_mask)
            if num < self.min_region_sizes.min():
                continue
            
            # derive intersection with void
            void_intersection = np.count_nonzero(np.logical_and(pred_mask, void_mask))
            
            # init prediction instance
            pred_instance = {
                "pred_id": idx,
                "label": label,
                "label_id": label_id,
                "score": score,
                "count": num,
                "void_intersection": void_intersection,
                "uuid": uuid4()
            }

            # match with gt
            matched_gt = []
            # go thru all gt instances with matching label
            for (gt_num, gt_inst) in enumerate(gt2pred[label]):
                # derive intersection
                intersection = np.count_nonzero(np.logical_and(sample["instance_data"].instance_ids_mask == gt_inst["instance_id"], pred_mask))

                # if intersection is greater than 0:
                #   add copy of gt to matched_gt
                #   add copy of prediction to matched_pred
                # if intersection is less equal 0 will not be added to matched_gt and matched_pred
                if intersection > 0:
                    
                    # copy gt and pred instance but remove matched field to avoid confusion
                    gt_copy = deepcopy(gt_inst)
                    del gt_copy["matched_pred"]
                    pred_copy = deepcopy(pred_instance)

                    # derive intersection
                    gt_copy["intersection"] = intersection
                    pred_copy["intersection"] = intersection
                    
                    # compute iou
                    iou = (float(intersection) / (gt_copy["count"] + pred_copy["count"] - intersection))
                    gt_copy["iou"] = iou
                    pred_copy["iou"] = iou
                    
                    # add to matched lists
                    matched_gt.append(gt_copy)
                    gt2pred[label][gt_num]["matched_pred"].append(pred_copy)
                    
            pred_instance["matched_gt"] = matched_gt
            pred2gt[label].append(pred_instance)
        
        return gt2pred, pred2gt
    
    
    def evaluate_matches(self, matches):
        
        ious = self.ious

        # reserve res tables
        # M, L, I
        # M: min region sizes, L: number of labels, I: possible iou
        ap = np.zeros((len(self.min_region_sizes), len(self.label_dict), len(ious)), np.float32)
        rc = np.zeros((len(self.min_region_sizes), len(self.label_dict), len(ious)), np.float32)

        # iterate over the min region sizes
        for di, min_region_size in enumerate(self.min_region_sizes):

            # go through the ious
            for oi, iou_th in enumerate(ious):
                
                # make list of visited predictions based on uuids
                pred_visited = {}
                for m in matches:
                    for label in self.label_list:
                        for p in matches[m]["pred2gt"][label]:
                            if "uuid" in p:
                                pred_visited[p["uuid"]] = False

                # go through the labels
                for li, label in enumerate(self.label_list):
                    
                    y_true = np.empty(0)
                    y_score = np.empty(0)
                    hard_false_negatives = 0
                    has_gt = False
                    has_pred = False
                    
                    for m in matches:
                        
                        pred_instances = matches[m]["pred2gt"][label]
                        gt_instances = matches[m]["gt2pred"][label]
                        
                        # filter groups in ground truth
                        gt_instances = [gt for gt in gt_instances
                            if gt["instance_id"] >= 0 and gt["count"] >= min_region_size
                        ]
                        
                        if gt_instances:
                            has_gt = True
                        if pred_instances:
                            has_pred = True

                        cur_true = np.ones(len(gt_instances))
                        cur_score = np.ones(len(gt_instances)) * (-float("inf"))
                        cur_match = np.zeros(len(gt_instances), dtype=bool)
                        
                        # collect matches
                        for (gti, gt) in enumerate(gt_instances):
                            found_match = False
                            
                            for pred in gt["matched_pred"]:
                                
                                # greedy assignments
                                if pred_visited[pred["uuid"]]:
                                    continue

                                iou = pred["iou"]
                                if iou > iou_th:
                                    score = pred["score"]
                                    # if already have a prediction for this gt, 
                                    # the prediction with the lower score is automatically a FP
                                    if cur_match[gti]:
                                        max_score = max(cur_score[gti], score)
                                        min_score = min(cur_score[gti], score)
                                        cur_score[gti] = max_score
                                        # append false positive
                                        cur_true = np.append(cur_true, 0)
                                        cur_score = np.append(cur_score, min_score)
                                        cur_match = np.append(cur_match, True)
                                    # otherwise set score
                                    else:
                                        found_match = True
                                        cur_match[gti] = True
                                        cur_score[gti] = score
                                        pred_visited[pred["uuid"]] = True
                                        
                            if not found_match:
                                hard_false_negatives += 1
                                
                        # remove non-matched ground truth instances
                        cur_true = cur_true[cur_match == True]
                        cur_score = cur_score[cur_match == True]

                        # collect non-matched predictions as false positive
                        for pred in pred_instances:
                            found_gt = False
                            for gt in pred["matched_gt"]:
                                iou = gt["iou"]
                                if iou > iou_th:
                                    found_gt = True
                                    break
                            if not found_gt:
                                num_ignore = pred["void_intersection"]
                                for gt in pred["matched_gt"]:
                                    if gt["instance_id"] < 0:
                                        num_ignore += gt["intersection"]
                                        
                                    # small ground truth instances
                                    if (gt["count"] < min_region_size):
                                        num_ignore += gt["intersection"]
                                        
                                proportion_ignore = float(num_ignore) / pred["count"]
                                
                                # if not ignored append false positive
                                if proportion_ignore <= iou_th:
                                    cur_true = np.append(cur_true, 0)
                                    score = pred["score"]
                                    cur_score = np.append(cur_score, score)

                        # append to overall results
                        y_true = np.append(y_true, cur_true)
                        y_score = np.append(y_score, cur_score)

                    # compute average precision
                    if has_gt and has_pred:
                        # compute precision recall curve first

                        # sorting and cumsum
                        score_arg_sort = np.argsort(y_score)
                        y_score_sorted = y_score[score_arg_sort]
                        y_true_sorted = y_true[score_arg_sort]
                        y_true_sorted_cumsum = np.cumsum(y_true_sorted)

                        # unique thresholds
                        (thresholds, unique_indices) = np.unique(y_score_sorted, return_index=True)
                        num_prec_recall = len(unique_indices) + 1

                        # prepare precision recall
                        num_examples = len(y_score_sorted)
                        # https://github.com/ScanNet/ScanNet/pull/26
                        # all predictions are non-matched but also all of them are ignored and not counted as FP
                        # y_true_sorted_cumsum is empty
                        # num_true_examples = y_true_sorted_cumsum[-1]
                        num_true_examples = (
                            y_true_sorted_cumsum[-1]
                            if len(y_true_sorted_cumsum) > 0
                            else 0
                        )
                        precision = np.zeros(num_prec_recall)
                        recall = np.zeros(num_prec_recall)

                        # deal with the first point
                        y_true_sorted_cumsum = np.append(y_true_sorted_cumsum, 0)
                        # deal with remaining
                        for idx_res, idx_scores in enumerate(unique_indices):
                            cumsum = y_true_sorted_cumsum[idx_scores - 1]
                            tp = num_true_examples - cumsum
                            fp = num_examples - idx_scores - tp
                            fn = cumsum + hard_false_negatives
                            p = float(tp) / (tp + fp)
                            r = float(tp) / (tp + fn)
                            precision[idx_res] = p
                            recall[idx_res] = r

                        # recall is the first point on recall curve
                        rc_current = recall[0]

                        # first point in curve is artificial
                        precision[-1] = 1.
                        recall[-1] = 0.

                        # compute average of precision-recall curve
                        recall_for_conv = np.copy(recall)
                        recall_for_conv = np.append(recall_for_conv[0], recall_for_conv)
                        recall_for_conv = np.append(recall_for_conv, 0.)

                        stepWidths = np.convolve(recall_for_conv, [-0.5, 0, 0.5], "valid")
                        # integrate is now simply a dot product
                        ap_current = np.dot(precision, stepWidths)

                    elif has_gt:
                        ap_current = 0.0
                        rc_current = 0.0
                    else:
                        ap_current = float("nan")
                        rc_current = float("nan")
                        
                    ap[di, li, oi] = ap_current
                    rc[di, li, oi] = rc_current
                    
        return ap, rc
    
    
    def compute_averages(self, ap_scores, rc_scores):
        
        o50 = np.where(np.isclose(self.ious, 0.5))
        o25 = np.where(np.isclose(self.ious, 0.25))
        oAllBut25 = np.where(np.logical_not(np.isclose(self.ious, 0.25)))
        avg_dict = {}
        
        avg_dict["all_ap"] = np.nanmean(ap_scores[:, :, oAllBut25])
        avg_dict["all_ap_50"] = np.nanmean(ap_scores[:, :, o50])
        avg_dict["all_ap_25"] = np.nanmean(ap_scores[:, :, o25])
        
        avg_dict["all_rc"] = np.nanmean(rc_scores[:, :, oAllBut25])
        avg_dict["all_rc_50"] = np.nanmean(rc_scores[:, :, o50])
        avg_dict["all_rc_25"] = np.nanmean(rc_scores[:, :, o25])
        
        avg_dict["classes"] = {}
        for (li, label_name) in enumerate(self.label_list):
            avg_dict["classes"][label_name] = {}
            avg_dict["classes"][label_name]["ap"] = np.average(ap_scores[:, li, oAllBut25])
            avg_dict["classes"][label_name]["ap50"] = np.average(ap_scores[:, li, o50])
            avg_dict["classes"][label_name]["ap25"] = np.average(ap_scores[:, li, o25])
            
            avg_dict["classes"][label_name]["rc"] = np.average(rc_scores[:, li, oAllBut25])
            avg_dict["classes"][label_name]["rc50"] = np.average(rc_scores[:, li, o50])
            avg_dict["classes"][label_name]["rc25"] = np.average(rc_scores[:, li, o25])
            
        return avg_dict


    def evaluate(self, data, multi=True):
        matches = {}

        if self.num_workers > 1 and multi:
            ctx = multiprocessing.get_context('spawn')
            with ctx.Pool(self.num_workers) as p:
                results = p.map(self.associate_instances, data)
        else:
            results = [self.associate_instances(sample) for sample in data]
                        
            
        for sample, (gt2pred, pred2gt) in zip(data, results):
            matches[sample["scene_id"]] = {
                "gt2pred": gt2pred,
                "pred2gt": pred2gt
            }
        
        ap_scores, rc_scores = self.evaluate_matches(matches)
        avg_dict = self.compute_averages(ap_scores, rc_scores)
        
        return avg_dict

    def associate_chunk(self, data, multi=True):
        matches = {}

        if self.num_workers > 1 and multi:
            ctx = multiprocessing.get_context('spawn')
            with ctx.Pool(self.num_workers) as p:
                results = p.map(self.associate_instances, data)
        else:
            results = [self.associate_instances(sample) for sample in data]
                        
            
        for sample, (gt2pred, pred2gt) in zip(data, results):
            matches[sample["scene_id"]] = {
                "gt2pred": gt2pred,
                "pred2gt": pred2gt
            }
        
        return matches
    
    def evaluate_chunks(self, matches):
        ap_scores, rc_scores = self.evaluate_matches(matches)
        avg_dict = self.compute_averages(ap_scores, rc_scores)
        
        return avg_dict