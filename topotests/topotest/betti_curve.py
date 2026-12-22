"""
Betti Curve module for topological data analysis.

This module provides functions and classes for computing Betti curves
(Betti numbers as a function of filtration parameter) as an alternative
to the Euler Characteristic Curve (ECC).

Betti numbers:
- β₀: number of connected components
- β₁: number of "holes" (1-dimensional cycles)
- β₂: number of "voids" (2-dimensional cavities)
- etc.

The Betti curve tracks how these numbers change as the filtration parameter
(radius) increases.
"""

import numpy as np
import gudhi as gd
import scipy.interpolate as spi
import random
from typing import Optional, Tuple, List


def compute_betti_curve_alpha(
    point_cloud: np.ndarray,
    max_homology_dim: int = 1
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """
    Computes Betti curves built on top of Alpha Complex.
    
    The Betti curve tracks Betti numbers β_k(r) as functions of the 
    filtration parameter r.
    
    Parameters
    ----------
    point_cloud : np.ndarray
        Data points of shape (n_points, dimension)
    max_homology_dim : int
        Maximum homology dimension to compute (default: 1 for β₀ and β₁)
    
    Returns
    -------
    filtration_values : np.ndarray
        Sorted unique filtration values where Betti numbers change
    betti_curves : List[np.ndarray]
        List of arrays, one per homology dimension. Each array contains
        the Betti number values at the corresponding filtration values.
    """
    if len(point_cloud.shape) == 1:
        point_cloud = point_cloud.reshape(-1, 1)
    
    points_n, points_dim = point_cloud.shape
    factor = points_n ** (2.0 / points_dim)
    
    # Build Alpha Complex
    alpha_complex = gd.AlphaComplex(points=point_cloud)
    simplex_tree = alpha_complex.create_simplex_tree()
    simplex_tree.compute_persistence()
    
    # Get persistence pairs
    persistence = simplex_tree.persistence()
    
    # Collect all birth and death times
    events = set()
    for dim, (birth, death) in persistence:
        if dim <= max_homology_dim:
            events.add(birth)
            if death != float('inf'):
                events.add(death)
    
    if not events:
        # If no events, return trivial curve
        return np.array([0.0]), [np.array([points_n if d == 0 else 0]) 
                                  for d in range(max_homology_dim + 1)]
    
    filtration_values = np.sort(list(events))
    
    # Compute Betti numbers at each filtration value
    betti_curves = []
    for dim in range(max_homology_dim + 1):
        betti_at_filt = []
        for filt_val in filtration_values:
            betti = 0
            for d, (birth, death) in persistence:
                if d == dim and birth <= filt_val and (death > filt_val or death == float('inf')):
                    betti += 1
            betti_at_filt.append(betti)
        betti_curves.append(np.array(betti_at_filt))
    
    # Normalize filtration values
    filtration_values = filtration_values * factor
    
    # Normalize Betti numbers
    betti_curves = [curve / points_n for curve in betti_curves]
    
    return filtration_values, betti_curves


def compute_betti_curve_alpha_fast(
    point_cloud: np.ndarray,
    max_homology_dim: int = 1,
    betti_precision: str = "fast", #safe
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """
    Fast vectorized Betti curve computation using Alpha Complex.
    
    Avoids nested loops by using numpy broadcasting. ~5-10x faster than
    compute_betti_curve_alpha for typical point clouds.
    
    Parameters
    ----------
    point_cloud : np.ndarray
        Data points of shape (n_points, dimension)
    max_homology_dim : int
        Maximum homology dimension to compute (default: 1 for β₀ and β₁)
    
    Returns
    -------
    filtration_values : np.ndarray
        Sorted unique filtration values where Betti numbers change
    betti_curves : List[np.ndarray]
        List of arrays, one per homology dimension.
    """
    if len(point_cloud.shape) == 1:
        point_cloud = point_cloud.reshape(-1, 1)
    
    points_n, points_dim = point_cloud.shape
    factor = points_n ** (2.0 / points_dim)
    
    alpha_complex = gd.AlphaComplex(points=point_cloud, precision=betti_precision)
    simplex_tree = alpha_complex.create_simplex_tree()
    simplex_tree.compute_persistence()
    
    persistence = simplex_tree.persistence()
    
    events = set()
    for dim, (birth, death) in persistence:
        if dim <= max_homology_dim:
            events.add(birth)
            if death != float('inf'):
                events.add(death)
    
    if not events:
        return np.array([0.0]), [np.array([points_n if d == 0 else 0]) 
                                  for d in range(max_homology_dim + 1)]
    
    filtration_values = np.sort(list(events))
    
    # Vectorized: group persistence pairs by dimension
    betti_curves = []
    for dim in range(max_homology_dim + 1):
        births = []
        deaths = []
        for d, (b, death) in persistence:
            if d == dim:
                births.append(b)
                deaths.append(death if death != float('inf') else filtration_values[-1] + 1)
        
        if not births:
            betti_curves.append(np.zeros(len(filtration_values)))
            continue
        
        births = np.array(births)
        deaths = np.array(deaths)
        
        # Vectorized count: (births <= f) & (deaths > f) for all f at once
        betti = np.sum(
            (births[None, :] <= filtration_values[:, None]) &
            (deaths[None, :] > filtration_values[:, None]),
            axis=1
        )
        betti_curves.append(betti.astype(float))
    
    filtration_values = filtration_values * factor
    betti_curves = [curve / points_n for curve in betti_curves]
    
    return filtration_values, betti_curves


def compute_betti_curve_rips(
    point_cloud: np.ndarray,
    max_homology_dim: int = 1,
    max_edge_length: float = float('inf')
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """
    Computes Betti curves built on top of Rips Complex.
    
    Parameters
    ----------
    point_cloud : np.ndarray
        Data points of shape (n_points, dimension)
    max_homology_dim : int
        Maximum homology dimension to compute
    max_edge_length : float
        Maximum edge length for Rips complex
    
    Returns
    -------
    filtration_values : np.ndarray
        Sorted unique filtration values
    betti_curves : List[np.ndarray]
        Betti curves for each homology dimension
    """
    if len(point_cloud.shape) == 1:
        point_cloud = point_cloud.reshape(-1, 1)
    
    points_n, points_dim = point_cloud.shape
    factor = points_n ** (2.0 / points_dim)
    
    # Build Rips Complex
    rips_complex = gd.RipsComplex(points=point_cloud, max_edge_length=max_edge_length)
    simplex_tree = rips_complex.create_simplex_tree(max_dimension=max_homology_dim + 1)
    simplex_tree.compute_persistence()
    
    persistence = simplex_tree.persistence()
    
    # Collect all birth and death times
    events = set()
    for dim, (birth, death) in persistence:
        if dim <= max_homology_dim:
            events.add(birth)
            if death != float('inf'):
                events.add(death)
    
    if not events:
        return np.array([0.0]), [np.array([points_n if d == 0 else 0]) 
                                  for d in range(max_homology_dim + 1)]
    
    filtration_values = np.sort(list(events))
    
    # Compute Betti numbers at each filtration value
    betti_curves = []
    for dim in range(max_homology_dim + 1):
        betti_at_filt = []
        for filt_val in filtration_values:
            betti = 0
            for d, (birth, death) in persistence:
                if d == dim and birth <= filt_val and (death > filt_val or death == float('inf')):
                    betti += 1
            betti_at_filt.append(betti)
        betti_curves.append(np.array(betti_at_filt))
    
    # Normalize
    filtration_values = filtration_values * factor
    betti_curves = [curve / points_n for curve in betti_curves]
    
    return filtration_values, betti_curves


def compute_betti_curve(
    point_cloud: np.ndarray,
    max_homology_dim: int = 1,
    complex_type: str = "alpha"
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """
    Computes Betti curves for a point cloud.
    
    This is the main interface function that dispatches to the appropriate
    complex type.
    
    Parameters
    ----------
    point_cloud : np.ndarray
        Data points
    max_homology_dim : int
        Maximum homology dimension
    complex_type : str
        Type of simplicial complex: "alpha" or "rips"
    
    Returns
    -------
    filtration_values, betti_curves
    """
    if complex_type == "alpha":
        return compute_betti_curve_alpha(point_cloud, max_homology_dim)
    elif complex_type == "alpha_fast":
        return compute_betti_curve_alpha_fast(point_cloud, max_homology_dim)
    elif complex_type == "rips":
        return compute_betti_curve_rips(point_cloud, max_homology_dim)
    else:
        raise ValueError(f"Unknown complex_type: {complex_type}. Use 'alpha', 'alpha_fast', or 'rips'.")


class betti_curve_representation:
    """
    A class to represent Betti curves for statistical testing.
    
    Similar to ecc_representation but tracks multiple Betti curves
    (one per homology dimension).
    
    Attributes
    ----------
    xs : np.ndarray
        Grid of filtration values for interpolation
    representations : List[np.ndarray]
        Average Betti curves for each dimension
    max_range : float
        Maximum filtration value
    n_interpolation_points : int
        Number of points for interpolation
    norm : str
        Distance norm: 'sup', 'l1', or 'l2'
    mode : str
        'approximate' (recommended) or 'exact'
    max_homology_dim : int
        Maximum homology dimension tracked
    fitted : bool
        Whether fit() has been called
    
    Methods
    -------
    fit(samples, transform=False)
        Compute average Betti curves from samples
    transform(samples)
        Transform samples to the fitted grid
    compute_distance_from_representation(betti_curves)
        Compute distance from the average curves
    """
    
    def __init__(
        self,
        norm: str = "sup",
        n_interpolation_points: int = 20000,
        mode: str = "approximate",
        max_homology_dim: int = 1,
        complex_type: str = "alpha"
    ):
        self.xs = None
        self.representations = None  # List of average Betti curves
        self.max_range = -np.inf
        self.n_interpolation_points = n_interpolation_points
        self.norm = norm
        self.mode = mode
        self.approximate_n_pilot = 1000
        self.fitted = False
        self.max_homology_dim = max_homology_dim
        self.complex_type = complex_type
    
    def _compute_betti_curve_for_sample(self, sample: np.ndarray):
        """Helper to compute Betti curve for a single sample."""
        return compute_betti_curve(
            sample,
            max_homology_dim=self.max_homology_dim,
            complex_type=self.complex_type
        )
    
    def _interpolate_betti_curves(
        self,
        filtration_values: np.ndarray,
        betti_curves: List[np.ndarray],
        grid: np.ndarray
    ) -> List[np.ndarray]:
        """Interpolate Betti curves onto a common grid."""
        interpolated = []
        for curve in betti_curves:
            # Use step interpolation (Betti curves are piecewise constant)
            interpolator = spi.interp1d(
                filtration_values, curve,
                kind="previous",
                fill_value="extrapolate",
                bounds_error=False
            )
            interpolated.append(interpolator(grid))
        return interpolated
    
    def fit(self, samples, transform: bool = False):
        """
        Fit the representation to a list of samples.
        
        Parameters
        ----------
        samples : List[np.ndarray]
            List of point clouds
        transform : bool
            If True, also return transformed representations and distances
        
        Returns
        -------
        If transform=True: (distances, representations)
        Otherwise: None
        """
        self.max_range = -np.inf
        all_betti_curves = []
        all_filtrations = []
        jumps = set()
        
        if self.mode == "exact":
            for sample in samples:
                filt_vals, betti_curves = self._compute_betti_curve_for_sample(sample)
                all_betti_curves.append(betti_curves)
                all_filtrations.append(filt_vals)
                jumps.update(filt_vals)
                self.max_range = max(self.max_range, filt_vals[-1])
            
            self.xs = np.sort(list(jumps))
            self.representations = [self.xs * 0 for _ in range(self.max_homology_dim + 1)]
            
            representations_list = []
            for filt_vals, betti_curves in zip(all_filtrations, all_betti_curves):
                interp_curves = self._interpolate_betti_curves(filt_vals, betti_curves, self.xs)
                representations_list.append(interp_curves)
                for dim in range(self.max_homology_dim + 1):
                    self.representations[dim] += interp_curves[dim]
            
            for dim in range(self.max_homology_dim + 1):
                self.representations[dim] /= len(samples)
        
        else:  # approximate mode
            # Find jump positions based on pilot samples
            approximate_n_trials = min(self.approximate_n_pilot, len(samples))
            trial_samples = random.choices(samples, k=approximate_n_trials)
            jumps = set()
            
            for sample in trial_samples:
                filt_vals, _ = self._compute_betti_curve_for_sample(sample)
                self.max_range = max(self.max_range, filt_vals[-1])
                jumps.update(filt_vals)
            
            jumps = np.sort(list(jumps))
            jumps_step = max(int(len(jumps) / self.n_interpolation_points), 1)
            self.xs = jumps[::jumps_step]
            self.representations = [self.xs * 0 for _ in range(self.max_homology_dim + 1)]
            
            # Interpolate all samples on the grid
            representations_list = []
            for sample in samples:
                filt_vals, betti_curves = self._compute_betti_curve_for_sample(sample)
                # Filter to max_range
                mask = filt_vals < self.max_range
                filt_vals = filt_vals[mask] if mask.any() else filt_vals
                betti_curves = [curve[mask] if mask.any() else curve for curve in betti_curves]
                
                interp_curves = self._interpolate_betti_curves(filt_vals, betti_curves, self.xs)
                representations_list.append(interp_curves)
                
                for dim in range(self.max_homology_dim + 1):
                    self.representations[dim] += interp_curves[dim]
            
            for dim in range(self.max_homology_dim + 1):
                self.representations[dim] /= len(samples)
        
        self.fitted = True
        
        if transform:
            distances = [self.compute_distance_from_representation(rep) for rep in representations_list]
            return distances, representations_list
        
        return None
    
    def compute_distance_from_representation(self, betti_curves: List[np.ndarray]) -> float:
        """
        Compute distance between given Betti curves and the average.
        
        The distance is computed as the sum of distances for each dimension.
        
        Parameters
        ----------
        betti_curves : List[np.ndarray]
            Betti curves to compare (one per dimension)
        
        Returns
        -------
        float
            Total distance
        """
        total_distance = 0.0
        
        for dim in range(self.max_homology_dim + 1):
            diff = betti_curves[dim] - self.representations[dim]
            
            if self.norm == "l1":
                total_distance += np.trapz(np.abs(diff), x=self.xs)
            elif self.norm == "l2":
                total_distance += np.trapz(diff ** 2, x=self.xs)
            else:  # sup
                total_distance += np.max(np.abs(diff))
        
        return total_distance
    
    def transform(self, samples) -> Tuple[List[float], List[List[np.ndarray]]]:
        """
        Transform samples to the fitted representation grid.
        
        Parameters
        ----------
        samples : List[np.ndarray]
            List of point clouds
        
        Returns
        -------
        distances : List[float]
            Distances from the average for each sample
        representations : List[List[np.ndarray]]
            Betti curves for each sample
        """
        if not self.fitted:
            raise RuntimeError("Run fit() before transform()")
        
        distances = []
        representations = []
        
        for sample in samples:
            filt_vals, betti_curves = self._compute_betti_curve_for_sample(sample)
            
            # Filter to max_range
            mask = filt_vals < self.max_range
            if mask.any():
                filt_vals = filt_vals[mask]
                betti_curves = [curve[mask] for curve in betti_curves]
            
            interp_curves = self._interpolate_betti_curves(filt_vals, betti_curves, self.xs)
            representations.append(interp_curves)
            distances.append(self.compute_distance_from_representation(interp_curves))
        
        return distances, representations
    
    def fit_transform(self, samples):
        """Fit and transform in one call."""
        return self.fit(samples, transform=True)


def betti_curve_distance(
    betti1: Tuple[np.ndarray, List[np.ndarray]],
    betti2: Tuple[np.ndarray, List[np.ndarray]],
    norm: str = "sup",
    n_interpolation_points: int = 2000
) -> float:
    """
    Compute distance between two Betti curves.
    
    Parameters
    ----------
    betti1 : Tuple[np.ndarray, List[np.ndarray]]
        First Betti curve (filtration_values, betti_curves)
    betti2 : Tuple[np.ndarray, List[np.ndarray]]
        Second Betti curve
    norm : str
        Distance norm: 'sup', 'l1', 'l2'
    n_interpolation_points : int
        Number of points for interpolation grid
    
    Returns
    -------
    float
        Total distance between the Betti curves
    """
    filt1, curves1 = betti1
    filt2, curves2 = betti2
    
    # Create common grid
    filt_max = max(filt1[-1], filt2[-1])
    grid = np.linspace(0, filt_max, n_interpolation_points)
    
    total_distance = 0.0
    n_dims = min(len(curves1), len(curves2))
    
    for dim in range(n_dims):
        # Interpolate both curves
        interp1 = spi.interp1d(filt1, curves1[dim], kind="previous",
                               fill_value="extrapolate", bounds_error=False)
        interp2 = spi.interp1d(filt2, curves2[dim], kind="previous",
                               fill_value="extrapolate", bounds_error=False)
        
        y1 = interp1(grid)
        y2 = interp2(grid)
        diff = y1 - y2
        
        if norm == "l1":
            total_distance += np.trapz(np.abs(diff), x=grid)
        elif norm == "l2":
            total_distance += np.trapz(diff ** 2, x=grid)
        else:  # sup
            total_distance += np.max(np.abs(diff))
    
    return total_distance
