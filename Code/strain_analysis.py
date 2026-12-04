"""Calculate cell strains using the full-field O1 and O3 reference configurations."""
import math
import numpy as np

METRICS = ('angular_index', 'normal_parallel', 'normal_perpendicular')


def measure_basis(polygons):
    """Measure the layer vector DC and cross-layer vector DA, with physical y upward."""
    points = np.array(polygons, dtype=float, copy=True)
    points[:, :, 1] *= -1
    layer = points[:, 2] - points[:, 3]
    cross_layer = points[:, 0] - points[:, 3]
    length = np.linalg.norm(layer, axis=1)
    if np.any(length <= 0):
        raise ValueError('The layer vector must have positive length.')
    unit = layer / length[:, None]
    parallel = np.sum(cross_layer * unit, axis=1)
    height = unit[:, 0] * cross_layer[:, 1] - unit[:, 1] * cross_layer[:, 0]
    if np.any(height <= 0):
        raise ValueError('The ordered mesh cell must have positive height.')
    return {'length': length, 'b_parallel': parallel, 'height': height,
            'theta_raw': np.arctan2(height, parallel)}


def relative_angle_strain(theta, reference, mirrored):
    """Use the supplementary angle for O3 cells with the opposite tilt."""
    theta = np.asarray(theta, dtype=float)
    reference = np.asarray(reference, dtype=float)
    if np.any(reference <= 0):
        raise ValueError('The reference angle must be positive.')
    return (np.where(mirrored, np.pi - theta, theta) - reference) / reference


def compute_strains(polygons, phases):
    phases = np.asarray(phases)
    if not set(phases).issubset({'O1', 'O3'}):
        raise ValueError('Phase references are defined for O1 and O3.')
    basis = measure_basis(polygons)
    parallel = basis['b_parallel']
    o3 = parallel[phases == 'O3']
    vote = np.sign(o3).sum()
    majority_sign = 1 if vote > 0 or (vote == 0 and o3.sum() >= 0) else -1
    mirrored = (phases == 'O3') & (parallel * majority_sign < 0)
    aligned = np.where(phases == 'O3', majority_sign * np.abs(parallel), parallel)
    length_ref = np.empty(len(phases))
    height_ref = np.empty(len(phases))
    angle_ref = np.empty(len(phases))
    references = []
    for phase in sorted(set(phases)):
        mask = phases == phase
        length = basis['length'][mask].mean()
        height = basis['height'][mask].mean()
        offset = aligned[mask].mean()
        angle = math.atan2(height, offset)
        length_ref[mask], height_ref[mask], angle_ref[mask] = length, height, angle
        references.append({
            'reference_phase': phase, 'n_quads': int(mask.sum()), 'a0_parallel_px': length,
            'a0_normal_px': 0., 'b0_parallel_px': offset, 'b0_normal_px': height,
            'theta0_deg': math.degrees(angle), 'theta0_rad': angle,
            'parallel_length_reference_px': length, 'height_reference_px': height,
            'mean_individual_angle_deg': np.degrees(np.arctan2(basis['height'][mask], aligned[mask])).mean(),
            'n_mirrored': int(mirrored[mask].sum()), 'canonical_tilt_sign': majority_sign if phase == 'O3' else 0,
        })
    basis.update(mirrored=mirrored, angular_index=relative_angle_strain(basis['theta_raw'], angle_ref, mirrored),
                 normal_parallel=basis['length'] / length_ref - 1,
                 normal_perpendicular=basis['height'] / height_ref - 1)
    return basis, references
