"""Automatic triage of predicted masks before 3D fitting; nobody edits by hand.

SAM2's own score says how sure the network is, not whether it picked the right
object. A rigid object gives an independent test: with correct poses, one body must
project onto every silhouette. For each view we therefore

0. handheld poses only: slide each training camera parallel to the table so that its
   silhouette and the common body coincide (height and tilt come from the table and
   are not touched). Without this step pose drift looks like a wrong mask,
1. build a voxel body from the OTHER trusted training views (leave-one-out),
2. compare its projection with the mask (IoU, centre offset) and trust or suspect,
3. repair a suspect from RGB again: keep the SAM instances that match the body, or
   ask SAM2 once more with a box and points taken from the projected body,
4. measure again and leave the view out of the fit when it still disagrees.

The projected body is only a prompt and a referee. It is never written as a mask.
Views held out for evaluation never vote, are never repaired or removed, and take
their pose correction from neighbouring training views, not from their own mask. Saved predictions, labels, RGB and
poses are read only. An error shared by most views, and a uniform scale error,
cannot be seen by this test.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import cv2
import numpy as np
from transparent3d.geometry import validate_pose
from transparent3d.pose_consistency import common_volume, project, render

VERSION = 'cross-view-mask-reliability-v3'
DEFAULTS = dict(enabled=True, repair=True, min_views=10, grid=56, vote=.75, accept_iou=.85, max_offset_mm=10.,
                min_trusted_fraction=.5, min_gain=.02, min_predicted_iou=.5, min_stability=.8,
                align=True, align_rounds=3, align_damping=1., align_limit_mm=30.)
# A loose vote tolerates bad masks but lets the body grow where only a few (often low)
# cameras cut it, and would then reject exactly those cameras. Stricter bodies compete.
STRICTER_VOTES = (.85, .92)
EXACT_POSES = ('calibrated', 'robot_hand_eye', 'synthetic_ground_truth')


@dataclass
class Candidate:
    """One view. mask is None when segmentation returned nothing."""
    name: str
    mask: np.ndarray | None
    pose: np.ndarray
    holdout: bool = False
    order: int | None = None  # capture order, for interpolating drift


def resolve_options(options=None):
    options = dict(options or {}); unknown = set(options)-set(DEFAULTS)
    if unknown: raise ValueError(f'Tham số mask_reliability không được hỗ trợ: {sorted(unknown)}')
    result = dict(DEFAULTS, **options)
    if any(not isinstance(result[k], bool) for k in ('enabled', 'repair', 'align')):
        raise ValueError('mask_reliability cần enabled, repair và align là true hoặc false.')
    if int(result['min_views']) < 6 or not 24 <= int(result['grid']) <= 128:
        raise ValueError('mask_reliability cần min_views ≥6, grid 24–128.')
    if any(not 0 < float(result[k]) <= 1 for k in ('accept_iou', 'min_predicted_iou', 'min_stability')) or \
            not .5 < result['vote'] <= 1 or not .5 <= result['min_trusted_fraction'] <= 1 or \
            not 0 <= result['min_gain'] < 1 or result['max_offset_mm'] <= 0 or \
            not 1 <= int(result['align_rounds']) <= 10 or result['align_damping'] <= 0 or not 0 < result['align_limit_mm'] <= 50:
        raise ValueError('Ngưỡng mask_reliability không hợp lệ.')
    return result


def usable(mask):
    return mask is not None and bool(mask.any()) and not (mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())


def iou(a, b):
    a, b = a > 0, b > 0
    return float(np.count_nonzero(a&b)/max(1, np.count_nonzero(a|b)))


def best_shift(mask, body, limit):
    """Image shift (dx, dy) in pixels that puts body on mask with the largest overlap."""
    x, y, w, h = cv2.boundingRect(np.uint8(body > 0)); limit = max(1, int(limit))
    padded = cv2.copyMakeBorder(np.uint8(mask > 0), limit, limit, limit, limit, cv2.BORDER_CONSTANT)
    overlap = cv2.matchTemplate(padded[y:y+h+2*limit, x:x+w+2*limit].astype(np.float32), np.float32(body[y:y+h, x:x+w] > 0), cv2.TM_CCORR)
    if overlap.max() < 1: return np.zeros(2)
    rows, columns = np.where(overlap >= overlap.max()-.5)  # centre of a flat maximum
    return np.array([columns.mean()-limit, rows.mean()-limit])


class Referee:
    """Leave-one-out common body. Only training views ever vote."""
    def __init__(self, views, K, distortion=None, distortion_model='brown_conrady', options=None, cancelled=None):
        self.options = resolve_options(options); self.level = self.options['vote']; self.K = np.asarray(K, float); self.cancelled = cancelled
        self.distortion = None if distortion is None else np.asarray(distortion, float); self.model = distortion_model
        self.views = {v.name: Candidate(v.name, None if v.mask is None else np.uint8(np.asarray(v.mask) > 0), validate_pose(v.pose), bool(v.holdout),
                                        i if v.order is None else int(v.order)) for i, v in enumerate(views)}
        if len(self.views) != len(views): raise ValueError('Tên view bị trùng.')
        voters = [v for v in self.views.values() if not v.holdout and usable(v.mask)]
        if len(voters) < self.options['min_views']:
            raise ValueError(f"Chỉ có {len(voters)} mask huấn luyện dùng được, cần ≥{self.options['min_views']}")
        volume = common_volume([v.mask for v in voters], [v.pose for v in voters], self.K, self.distortion, self.model, self.options['grid'])
        self.points, self.step, self.centre = volume['points'], volume['step'], volume['centre']
        self.base = {n: v.pose for n, v in self.views.items()}; self.offsets = {n: np.zeros(2) for n in self.views}
        self.votes = {}; self.trusted = {v.name for v in voters}; self.shape = voters[0].mask.shape
        for v in voters: self.vote(v.name)

    def check_cancelled(self):
        if self.cancelled and self.cancelled(): raise InterruptedError('Đã dừng kiểm tra độ tin cậy mask.')

    def vote(self, name):
        """Record which voxels fall inside this view's mask; call again after a repair."""
        self.check_cancelled(); v = self.views[name]
        uv, inside = project(self.points, v.pose, self.K, v.mask.shape, self.distortion, self.model)
        self.votes[name] = (inside, inside&(v.mask[uv[:, 1], uv[:, 0]] > 0))

    def slide(self, name, offset):
        """Table-parallel world correction in metres: T' = T with t + R[:, :2] offset."""
        v = self.views[name]; self.offsets[name] = np.asarray(offset, float); pose = self.base[name].copy()
        pose[:3, 3] += pose[:3, :2]@self.offsets[name]; v.pose = pose
        if name in self.votes: self.vote(name)

    def align(self, rounds):
        """Alternate common body and per-view slide. Only trusted training views move."""
        limit = self.options['align_limit_mm']/1000
        for _ in range(int(rounds)):
            total = self.total(); update = {}
            for name in sorted(self.trusted):
                self.check_cancelled(); body = self.body(name, total); update[name] = self.offsets[name]
                if body is None: continue
                scale = self.scale(name); shift = best_shift(self.views[name].mask, body, limit/scale)*scale
                # On the table, motion across the line of sight is fully visible. Motion along
                # it only moves the silhouette vertically, like a taller object: damp it.
                left, visible, axes = np.linalg.svd(self.views[name].pose[:2, :2])
                gain = visible/(visible**2+np.array([0, self.options['align_damping']])**2)
                update[name] = update[name]+axes.T@(gain*(left.T@shift))
            middle = np.median(list(update.values()), axis=0)  # the common origin is not observable
            for name, offset in update.items():
                offset = offset-middle; self.slide(name, offset*min(1, limit/max(np.linalg.norm(offset), 1e-9)))

    def spread(self, names):
        """Other views take the drift of trusted neighbours in capture order.

        A suspect training view keeps its own slide if that fits the body better;
        a held-out view never does, its mask must not influence its pose.
        """
        known = sorted(names, key=lambda n: self.views[n].order); at = [self.views[n].order for n in known]
        drift = np.array([self.offsets[n] for n in known])
        for name, v in self.views.items():
            if name in names: continue
            own = self.offsets[name]; fit = lambda: self.score(name, v.mask, self.body(name, self.total()))['iou']
            keep = not v.holdout and v.mask is not None and name in self.votes; before = fit() if keep else 0
            self.slide(name, [np.interp(v.order, at, drift[:, k]) for k in (0, 1)])
            if keep and before >= fit(): self.slide(name, own)

    def total(self):
        seen = np.zeros(len(self.points), np.int32); votes = np.zeros(len(self.points), np.int32)
        for name in self.trusted: seen += self.votes[name][0]; votes += self.votes[name][1]
        return seen, votes

    def body(self, name, total):
        """Silhouette of the body supported by trusted views other than `name`."""
        seen, votes = total; count = len(self.trusted)
        if name in self.trusted: seen = seen-self.votes[name][0]; votes = votes-self.votes[name][1]; count -= 1
        hull = (seen >= max(5, .5*count))&(votes >= self.level*seen)
        v = self.views[name]; shape = self.shape if v.mask is None else v.mask.shape
        if hull.sum() < 30: return None
        uv, inside = project(self.points[hull], v.pose, self.K, shape, self.distortion, self.model)
        return render(uv[inside], shape, self.step/self.scale(name))

    def scale(self, name):
        pose = self.views[name].pose
        return float((pose[:3, :3]@self.centre+pose[:3, 3])[2]/np.sqrt(self.K[0, 0]*self.K[1, 1]))

    def score(self, name, mask, body):
        if mask is None or body is None or not mask.any(): return dict(iou=0., offset_mm=None, agrees=False)
        a, b = (cv2.moments(np.uint8(m > 0), binaryImage=True) for m in (mask, body))
        shift = np.hypot(a['m10']/a['m00']-b['m10']/b['m00'], a['m01']/a['m00']-b['m01']/b['m00'])*self.scale(name)*1000
        agreement = iou(mask, body)
        return dict(iou=agreement, offset_mm=float(shift), agrees=bool(usable(mask) and agreement >= self.options['accept_iou'] and shift <= self.options['max_offset_mm']))

    def score_all(self):
        total = self.total(); rows = {}
        for name, v in self.views.items(): self.check_cancelled(); rows[name] = self.score(name, v.mask, self.body(name, total))
        return rows, {n for n in self.votes if rows[n]['agrees']}

    def settle(self):
        """Keep the body most views agree with (consensus, as in RANSAC).

        Hypotheses differ in who votes and how strict the vote is. First every training
        view votes, with the tolerant level and two stricter ones. Then only the views
        that agreed vote: this helps when many masks are wrong but costs viewing
        directions. A later hypothesis wins only if strictly more views agree with it.
        """
        everyone = self.trusted; best = None
        def attempt(trusted):
            nonlocal best
            for level in (self.options['vote'], *[v for v in STRICTER_VOTES if v > self.options['vote']]):
                self.trusted, self.level = set(trusted), level; rows, chosen = self.score_all()
                if best is None or len(chosen) > len(best[1]): best = rows, chosen, set(trusted), level
        attempt(everyone)
        if len(best[1]) >= self.options['min_views'] and best[1] != everyone: attempt(best[1])
        rows, chosen, self.trusted, self.level = best
        return rows, chosen


def box_points(body):
    """SAM2 prompt from the projected body: padded box, three points on its axis."""
    yy, xx = np.where(body > 0); h, w = body.shape
    box = [int(max(0, xx.min()-4)), int(max(0, yy.min()-4)), int(min(w, xx.max()+5)), int(min(h, yy.max()+5))]
    distance = cv2.distanceTransform(np.uint8(body > 0), cv2.DIST_L2, 5)
    rows = [int(round(yy.min()+f*(yy.max()-yy.min()))) for f in (.25, .5, .75)]
    return box, [[int(np.argmax(distance[y])), y] for y in rows]


def instance_candidates(mask, instances, body):
    """SAM2 already separated objects: keep those lying mostly inside the body."""
    if mask is None or instances is None: return []
    allowed = cv2.dilate(np.uint8(body > 0), np.ones((9, 9), np.uint8)) > 0; pieces = []
    for index in np.unique(instances[mask > 0]):
        if not index: continue
        piece = (instances == index)&(mask > 0)
        if np.count_nonzero(piece&allowed) >= .5*np.count_nonzero(piece): pieces.append(piece)
    if not pieces: return []
    union = np.logical_or.reduce(pieces); options = pieces+([union] if len(pieces) > 1 else [])
    return [(p, dict(method='instance_selection')) for p in options if not np.array_equal(p, mask > 0)]


def sam_prompter(segmenter, options):
    """Second SAM2 query on a native-resolution crop around the projected body."""
    from transparent3d.foundation_segmentation import stability
    from transparent3d.geotrans_crop import crop_bounds
    def ask(image, roi, body):
        import torch
        from torch.nn import functional as F
        segmenter.load(); segmenter.activate('segmenter'); box, points = box_points(body)
        x0, y0, x1, y1 = crop_bounds(box, body.shape, .3); crop = image[y0:y1, x0:x1]
        values = segmenter.sam_processor(images=cv2.cvtColor(crop, cv2.COLOR_BGR2RGB),
            input_boxes=[[[box[0]-x0, box[1]-y0, box[2]-x0, box[3]-y0]]],
            input_points=[[[[x-x0, y-y0] for x, y in points]]], input_labels=[[[1]*len(points)]], return_tensors='pt')
        values = {k: v.to(segmenter.device) if torch.is_tensor(v) else v for k, v in values.items() if k != 'original_sizes'}
        with torch.inference_mode(): output = segmenter.sam(**values, multimask_output=True)
        planes = F.interpolate(output.pred_masks[0, 0, :, None].float(), size=crop.shape[:2], mode='bilinear', align_corners=False)[:, 0].cpu().numpy()
        result = []
        for plane, quality in zip(planes, output.iou_scores[0, 0].float().cpu().numpy()):
            steady = stability(plane)
            if quality < options['min_predicted_iou'] or steady < options['min_stability']: continue
            native = np.full(body.shape, -20., np.float32); native[y0:y1, x0:x1] = plane; native[roi == 0] = -20
            result.append((native > 0, dict(method='sam2_reprompt', predicted_iou=float(quality), stability=steady, box_xyxy=box, points_xy=points,
                                            probability=1/(1+np.exp(-np.clip(native, -20, 20))))))
        return result
    return ask


def triage(views, K, distortion=None, distortion_model='brown_conrady', options=None, load=None, prompt=None, cancelled=None, progress=None, estimated_poses=False):
    """Return (report, repaired {name: (mask, details)}).

    load(name) -> image BGR, ROI, instance raster or None. prompt(image, roi, body)
    -> [(mask, details)]. Without them, views are only scored and dropped.
    """
    options = resolve_options(options)
    report = dict(version=VERSION, status='unknown', reasons=[], options=options, per_view={}, thresholds_are_project_heuristics=True,
                  masks_are_confirmed_labels=False, heldout_masks_changed=False, metric_accuracy_verified=False)
    try: referee = Referee(views, K, distortion, distortion_model, options, cancelled)
    except ValueError as exc: report['reasons'].append(str(exc)); return report, {}
    training = [n for n, v in referee.views.items() if not v.holdout]
    align = options['align'] and estimated_poses
    if align:
        # Correct poses must stay put: slide only if clearly more views agree afterwards.
        first, chosen = referee.settle(); before = first, chosen, set(referee.trusted), referee.level
        report['trusted_before_alignment'] = len(chosen); referee.trusted = set(referee.votes)
        for _ in range(2):  # the second pass measures the slides against the better body
            referee.align(options['align_rounds']); first, chosen = referee.settle()
        if len(chosen) <= len(before[1])+.1*len(training):
            for name in referee.votes: referee.slide(name, (0, 0))
            first, chosen, referee.trusted, referee.level = before; align = False
            report['alignment'] = dict(applied=False, reason='Pose đã khớp; dịch thêm không làm nhiều góc đồng thuận hơn')
    else: first, chosen = referee.settle()
    repaired = {}
    if align and len(chosen) >= options['min_views']:
        referee.spread(chosen); first, chosen = referee.score_all()
    report.update(voxel_mm=referee.step*1000, training_views=len(training), trusted_before=len(chosen), vote_level=referee.level)
    # Without a trusted majority the body itself means nothing: leave every mask alone.
    if len(chosen) < max(options['min_views'], options['min_trusted_fraction']*len(training)):
        report.update(status='no_trusted_majority', per_view={n: dict(r, split='held_out' if referee.views[n].holdout else 'training', decision='unchanged') for n, r in first.items()})
        report['reasons'].append(f'Chỉ {len(chosen)}/{len(training)} góc huấn luyện khớp một khối chung'); return report, {}
    suspects = [n for n in training if n not in chosen]; total = referee.total(); attempts = {}
    for index, name in enumerate(suspects):
        referee.check_cancelled()
        if progress: progress(index, len(suspects), name)
        if not options['repair'] or load is None: continue
        body = referee.body(name, total); v = referee.views[name]
        if body is None or not usable(body): attempts[name] = 'Vật nằm ngoài hoặc chạm mép ảnh ở góc này'; continue
        image, roi, instances = load(name); before = first[name]['iou']
        best = None
        for source in (lambda: instance_candidates(v.mask, instances, body), lambda: prompt(image, roi, body) if prompt else []):
            for mask, details in source():
                placed = body
                if align:  # the interpolated drift is approximate; allow the remaining slide
                    dx, dy = best_shift(mask, body, options['max_offset_mm']/1000/referee.scale(name))
                    placed = cv2.warpAffine(body, np.float32([[1, 0, dx], [0, 1, dy]]), body.shape[::-1], flags=cv2.INTER_NEAREST)
                row = referee.score(name, np.uint8(mask), placed)
                if row['agrees'] and row['iou'] > before+options['min_gain'] and (best is None or row['iou'] > best[2]['iou']): best = (np.uint8(mask), details, row)
        if best is not None: repaired[name] = best[:2]
        else: attempts[name] = 'Không có mask RGB nào khớp khối chung'
    for name, (mask, _) in repaired.items(): referee.views[name].mask = mask; referee.vote(name); referee.trusted.add(name)
    if repaired or align:
        if align: referee.align(1)
        final, chosen = referee.score_all()
        if align: referee.spread(chosen); final, chosen = referee.score_all()
    else: final = first
    for name, v in referee.views.items():
        row = dict(final[name], split='held_out' if v.holdout else 'training', iou_before=first[name]['iou'], offset_before_mm=first[name]['offset_mm'])
        if align: row['slide_mm'] = (referee.offsets[name]*1000).tolist()
        if v.holdout: row['decision'] = 'missing' if v.mask is None else 'evaluation_only'
        elif name in chosen: row['decision'] = 'repaired' if name in repaired else 'accepted'
        else: row.update(decision='dropped', reason=attempts.get(name, 'Mask vẫn lệch khối chung')); repaired.pop(name, None)
        if name in repaired: row['repair'] = {k: x for k, x in repaired[name][1].items() if k != 'probability'}
        report['per_view'][name] = row
    names = lambda d: [n for n, r in report['per_view'].items() if r['decision'] == d]
    report.update(accepted=names('accepted'), repaired=names('repaired'), dropped=names('dropped'), missing_heldout=names('missing'),
                  disagreeing_heldout=[n for n in names('evaluation_only') if not report['per_view'][n]['agrees']],
                  median_iou=float(np.median([report['per_view'][n]['iou'] for n in chosen])))
    if align:
        size = np.array([np.linalg.norm(referee.offsets[n]) for n in chosen])*1000
        report['alignment'] = dict(applied=True, axes='world XY, table plane; height and tilt unchanged', heldout='interpolated from training neighbours, own mask not used',
                                   slide_mm=dict(median=float(np.median(size)), p90=float(np.percentile(size, 90)), max=float(size.max())), at_limit=int((size > .98*options['align_limit_mm']).sum()))
        report['poses'] = {n: v.pose.tolist() for n, v in referee.views.items()}
    if len(chosen) < options['min_views']: report['status'] = 'too_few_views'; report['reasons'].append(f'Chỉ còn {len(chosen)} góc tin được')
    else: report['status'] = 'ready'
    return report, repaired


def triage_session(source, config, out, records, poses_refined=False, checkpoint=None, device='cpu', failed=None, cancelled=None, progress=None):
    """Triage the saved automatic masks of one scan; write everything under `out`.

    Returns dict(report, masks_dir, metadata, excluded, pose_file). masks_dir is None
    when the evidence does not support any change; the caller keeps its old path.
    pose_file is a corrected copy of `records`, or None when poses were not moved.
    """
    from transparent3d.annotations import prediction_index
    from transparent3d.foundation_segmentation import FoundationSegmenter, enabled, mask_overlay
    from transparent3d.mask_regions import corrected_search_roi
    from transparent3d.geometry import workspace_roi
    from transparent3d.scene import intrinsics_matrix, read_json, write_image, write_json
    source, out = Path(source), Path(out); options = resolve_options(config.get('mask_reliability')); failed = failed or {}
    intr = read_json(source/'intrinsics.json'); K = intrinsics_matrix(intr); saved = prediction_index(source)
    volume = read_json(source/'workspace.json') if (source/'workspace.json').is_file() else config['workspace']
    stride = int(config.get('reconstruction', {}).get('holdout_stride', 5)); by_name = {}; views = []; rasters = {}
    for index, record in enumerate(records):
        if not record.get('pose_valid') or record.get('pose_quality', {}).get('loop_consistency_ok') is False: continue
        name = record['stem']; raster = None; entry = saved.get(name) or {}
        if name not in failed and entry.get('path'):
            raster = cv2.imread(str(source/entry['path']), 0)
            if raster is None or hashlib.sha256(raster.tobytes()).hexdigest() != entry.get('mask_sha256'):
                raise ValueError(f'Mask tự động {name} bị thiếu hoặc đã thay đổi sau khi phân đoạn.')
            rasters[name] = raster
        holdout = record.get('geometry_holdout')
        if holdout is None: holdout = bool(stride and len(records) >= 10 and record.get('sequence_index', index)%stride == stride-1)
        by_name[name] = record; views.append(Candidate(name, raster, np.array(record['T_cam_from_world'], float), bool(holdout), record.get('sequence_index', index)))
    estimated = bool(by_name) and not any(r.get('pose_source', 'unknown') in EXACT_POSES for r in by_name.values())

    def load(name):
        record = by_name[name]; image = cv2.imread(str(source/'color'/f'{name}.png')); path = source/'roi'/f'{name}.png'
        if image is None: raise ValueError(f'Không đọc được RGB {name}.')
        pose = np.array(record['T_cam_from_world'], float); size = float(volume['radius_m']), float(volume['height_m'])
        roi = cv2.imread(str(path), 0) if path.is_file() else workspace_roi(image.shape[:2], pose, K, *size)
        if poses_refined: roi = corrected_search_roi(image.shape[:2], pose, K, *size, roi)
        if record.get('user_box_xywh'):
            x, y, w, h = map(int, record['user_box_xywh']); chosen = np.zeros_like(roi); chosen[max(0, y):y+h, max(0, x):x+w] = 255; roi = roi&chosen
        instances = None; auxiliary = (saved.get(name) or {}).get('auxiliary_path')
        if name in rasters and auxiliary and (source/auxiliary).is_file():
            with np.load(source/auxiliary, allow_pickle=False) as data: instances = data['instances'].copy() if 'instances' in data.files else None
        return image, roi, instances

    segmenter = None; prompt = None
    if options['repair'] and enabled(config['segmentation'], checkpoint):
        segmenter = FoundationSegmenter(config['segmentation'].get('foundation', {}), device, cancelled); prompt = sam_prompter(segmenter, options)
    try: report, repaired = triage(views, K, intr.get('coeffs'), intr.get('distortion_model', 'brown_conrady'), options, load, prompt, cancelled, progress, estimated)
    finally:
        prompt = None
        if segmenter is not None:
            import torch
            segmenter.sam = segmenter.detector = None; segmenter = None
            if torch.cuda.is_available(): torch.cuda.empty_cache()
    report.update(failed_segmentation=dict(failed), scan_files_modified=False, applied=report['status'] == 'ready')
    corrected = report.pop('poses', None)
    result = dict(report=report, masks_dir=None, metadata=None, excluded={}, pose_file=None)
    if not report['applied']: write_json(out/'report.json', report); return result
    if corrected:
        rows = []
        for record in records:
            if record['stem'] in corrected:
                moved = np.linalg.norm(report['per_view'][record['stem']]['slide_mm'])
                record = dict(record, T_cam_from_world=corrected[record['stem']], silhouette_alignment=dict(version=VERSION, slide_mm=float(moved), axes='world XY'))
            rows.append(record)
        write_json(out/'aligned_frames.json', rows); result['pose_file'] = out/'aligned_frames.json'
    metadata = {}; excluded = {n: 'Tự loại: '+report['per_view'][n]['reason'] for n in report['dropped']}
    excluded.update({n: 'Góc giữ lại không có mask tự động; không sửa để giữ đánh giá độc lập' for n in report['missing_heldout']})
    for name in by_name:
        if name in excluded: continue
        if name in repaired:
            mask, details = repaired[name]; raster = np.uint8(mask > 0)*255
            entry = dict({k: v for k, v in details.items() if k != 'probability'}, method='cross_view_'+details['method'], version=VERSION,
                         source='automatic_prediction', human_reviewed=False, replaces_mask_sha256=(saved.get(name) or {}).get('mask_sha256') if name in rasters else None,
                         pretrained_weights_used=True, confidence_calibrated=False)
            if 'probability' in details:
                path = out/'auxiliary'/f'{name}.npz'; path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(path, probability=details['probability'].astype(np.float32))
                entry.update(auxiliary_path=str(path.resolve()), auxiliary_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            write_image(out/'overlays'/f'{name}.png', mask_overlay(cv2.imread(str(source/'color'/f'{name}.png')), raster))
        else: raster = rasters[name]; entry = dict(saved[name])
        entry.update(mask_sha256=hashlib.sha256(raster.tobytes()).hexdigest(), cross_view_check={k: report['per_view'][name].get(k) for k in ('decision', 'iou', 'offset_mm', 'iou_before')})
        write_image(out/'masks'/f'{name}.png', raster); metadata[name] = entry
    write_json(out/'report.json', report); write_json(out/'masks.json', metadata)
    result.update(masks_dir=out/'masks', metadata=metadata, excluded=excluded); return result


def message(report):
    """One sentence for the existing Studio status line and report."""
    if report['status'] == 'no_trusted_majority':
        return f"{report['reasons'][0]}. Không tự sửa vì chưa có mốc đáng tin; thường do pose trôi hoặc vật bị dịch, nên quét lại thay vì sửa từng mask."
    if report['status'] == 'too_few_views': return f"{report['reasons'][0]} sau khi tự sửa; cần quét thêm góc."
    if report['status'] != 'ready': return None
    dropped = report['dropped']; shown = ', '.join(dropped[:5])+('…' if len(dropped) > 5 else '')
    text = f"Tự kiểm {report['training_views']} góc dựng hình: nhận {len(report['accepted'])}, tự sửa {len(report['repaired'])}, bỏ {len(dropped)}"
    text += (f' ({shown})' if dropped else '')+'.'
    drift = report.get('alignment', {}).get('slide_mm', {}).get('p90', 0)
    if drift > report['options']['max_offset_mm']: text += f' Pose cầm tay trôi ngang tới {drift:.0f} mm (P90), đã tự bù theo silhouette; lần quét sau nên đặt vật trên bảng ArUco.'
    return text
