class DensityEngine:
    """
    Estimate crowd density within the camera's region of interest (ROI).

    Railway CCTV cameras typically observe only a portion of the full platform,
    so using local density inside the ROI (rather than the entire platform area)
    provides a more realistic indicator of stampede risk.
    """

    def __init__(self, roi_area_m2: float):
        self.roi_area_m2 = float(roi_area_m2)
        self.previous_density = None

    def compute(self, people_count: int, time_delta_sec: float):
        if self.roi_area_m2 <= 0.0:
            density = 0.0
        else:
            density = people_count / self.roi_area_m2

        if self.previous_density is None:
            growth_rate = 0.0
        else:
            growth_rate = (density - self.previous_density) / max(time_delta_sec, 1e-6)

        self.previous_density = density

        return {
            "crowd_density": density,
            "density_growth_rate": growth_rate,
        }
