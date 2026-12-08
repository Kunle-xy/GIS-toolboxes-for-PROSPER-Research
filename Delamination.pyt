"""ArcGIS Pro toolbox for detecting thermal anomalies on bridge decks."""

import math
import os
from tempfile import TemporaryDirectory

import arcpy
from arcpy.sa import FocalStatistics, NbrRectangle, SetNull

FT_TO_M = 0.3048
CELL_SIZE_M = 0.01
DEFAULT_WINDOW_FT = 9.0
DEFAULT_THRESHOLD = 1.75
DEFAULT_OPT_LO = 50
DEFAULT_OPT_HI = 200
DEFAULT_MIN_AREA = 0.269
DEFAULT_AREA_UNIT = "SQUARE_FEET_US"
AREA_UNITS = [
    "SQUARE_METERS", "SQUARE_CENTIMETERS", "SQUARE_MILLIMETERS",
    "SQUARE_FEET", "SQUARE_FEET_US", "SQUARE_INCHES", "SQUARE_YARDS",
]


def _prepare_band(source, band, boundary, reference, cell_size, workspace, name):
    """Clip a source band and resample it into the reference grid."""
    raster = arcpy.Raster(source)
    sr = raster.spatialReference
    if sr.type == "Unknown":
        raise ValueError(f"Define the {name} raster's coordinate system before running the tool.")
    if raster.bandCount < band:
        raise ValueError(f"The {name} raster must contain band {band}.")
    source_band = source if raster.bandCount == 1 else arcpy.ia.ExtractBand(source, [band])
    clipped = arcpy.management.Clip(
        source_band, "#", os.path.join(workspace, f"{name}_clip.tif"), boundary, "#", "ClippingGeometry"
    ).getOutput(0)
    clipped_sr = arcpy.Describe(clipped).spatialReference
    transformations = arcpy.ListTransformations(clipped_sr, reference) if clipped_sr != reference else []
    projected = arcpy.management.ProjectRaster(
        clipped, os.path.join(workspace, f"{name}_projected.tif"), reference, "BILINEAR", cell_size,
        transformations[0] if transformations else "#",
    ).getOutput(0)
    return arcpy.Raster(projected)


def _show_histogram(optical):
    import matplotlib.pyplot as plt
    import numpy as np

    pixels = arcpy.RasterToNumPyArray(optical, nodata_to_value=0)
    values = pixels[np.isfinite(pixels) & (pixels > 0) & (pixels <= 255)]
    fig, ax = plt.subplots()
    ax.hist(values, bins=np.arange(257), color="#286c87")
    ax.set(xlim=(0, 255), xlabel="Optical pixel value (band 3)", ylabel="Pixel count")
    try:
        plt.show()
    finally:
        plt.close(fig)


def _detect(thermal, optical, window, multiplier, lower, upper):
    neighborhood = NbrRectangle(window, window, "MAP")
    mean = FocalStatistics(thermal, neighborhood, "MEAN", "DATA")
    std = FocalStatistics(thermal, neighborhood, "STD", "DATA")
    outside_optical = (optical < lower) | (optical >= upper)
    return SetNull((thermal < mean + std * multiplier) | outside_optical, 1)


def _polygonize(findings, workspace, final_output, reference, area_unit, minimum_area):
    raster_path = os.path.join(workspace, "detections.tif")
    findings.save(raster_path)
    all_nodata = arcpy.management.GetRasterProperties(raster_path, "ALLNODATA").getOutput(0)
    folder, filename = os.path.split(final_output)
    if str(all_nodata).strip().lower() in ("1", "true"):
        arcpy.management.CreateFeatureclass(folder, filename, "POLYGON", spatial_reference=reference)
        arcpy.management.AddField(final_output, "POLY_AREA", "DOUBLE")
        return

    arcpy.AddMessage("Converting detected cells to polygons.")
    polygons = os.path.join(workspace, "detections.shp")
    arcpy.conversion.RasterToPolygon(raster_path, polygons, "NO_SIMPLIFY")
    arcpy.management.CalculateGeometryAttributes(polygons, [["POLY_AREA", "AREA"]], area_unit=area_unit)
    field = arcpy.AddFieldDelimiters(polygons, "POLY_AREA")
    retained = os.path.join(workspace, "retained.shp")
    arcpy.analysis.Select(polygons, retained, f"{field} >= {minimum_area}")
    if int(arcpy.management.GetCount(retained).getOutput(0)) == 0:
        arcpy.management.CopyFeatures(retained, final_output)
        return
    arcpy.management.EliminatePolygonPart(retained, final_output, "PERCENT", part_area_percent=20)
    arcpy.management.CalculateGeometryAttributes(final_output, [["POLY_AREA", "AREA"]], area_unit=area_unit)


def _parameter(label, name, datatype, *, default=None, choices=None, required=True, direction="Input"):
    param = arcpy.Parameter(
        displayName=label, name=name, datatype=datatype,
        parameterType="Required" if required else "Optional", direction=direction,
    )
    if default is not None:
        param.value = default
    if choices:
        param.filter.list = choices
    return param


class Toolbox:
    def __init__(self):
        self.label = "Delamination"
        self.alias = "delam"
        self.tools = [DetectDelamination]


class DetectDelamination:
    def __init__(self):
        self.label = "Detect Deck Delamination"
        self.description = "Detect local thermal anomalies inside a deck polygon and filter by optical brightness."
        self.canRunInBackground = False

    def getParameterInfo(self):
        area_units = _parameter("Area units", "area_units", "GPString", default=DEFAULT_AREA_UNIT)
        area_units.filter.type = "ValueList"
        area_units.filter.list = AREA_UNITS
        output = arcpy.Parameter(
            displayName="Output Delamination Polygons", name="out_delamination_polygons",
            datatype="DEFeatureClass", parameterType="Derived", direction="Output",
        )
        return [
            _parameter("Show optical histogram and stop", "show_plot", "GPBoolean", default=False, required=False),
            _parameter("Thermal raster", "thermal", "GPRasterLayer"),
            _parameter("Optical raster", "optical", "GPRasterLayer"),
            _parameter("Inclusion area (deck boundary)", "mask", "GPFeatureLayer", choices=["Polygon"]),
            _parameter("Optical lower bound (0–255)", "opt_lower", "GPDouble", default=DEFAULT_OPT_LO),
            _parameter("Optical upper bound (0–255)", "opt_upper", "GPDouble", default=DEFAULT_OPT_HI),
            _parameter("Minimum polygon area", "min_area", "GPDouble", default=DEFAULT_MIN_AREA),
            _parameter("Working directory (temporary outputs)", "work_dir", "DEFolder"),
            _parameter("Output directory", "out_dir", "DEFolder"),
            _parameter("Output file name prefix", "filename", "GPString"),
            area_units,
            _parameter("Threshold (standard deviation multiplier)", "threshold", "GPDouble",
                       default=DEFAULT_THRESHOLD, required=False),
            _parameter("Window size (feet)", "window_ft", "GPDouble", default=DEFAULT_WINDOW_FT, required=False),
            output,
        ]

    def isLicensed(self):
        return arcpy.CheckExtension("Spatial") in ("Available", "CheckedOut")

    def updateParameters(self, parameters):
        histogram_only = bool(parameters[0].value)
        for i in (4, 5, 6, 8, 9, 10, 11, 12):
            parameters[i].enabled = not histogram_only

    def updateMessages(self, parameters):
        if parameters[0].value:
            return
        lower, upper = parameters[4], parameters[5]
        for bound in (lower, upper):
            if bound.value is not None and not 0 <= float(bound.value) <= 255:
                bound.setErrorMessage("Use an 8-bit value between 0 and 255.")
        if lower.value is not None and upper.value is not None and float(lower.value) >= float(upper.value):
            upper.setErrorMessage("Upper bound must be greater than lower bound.")
        for i in (6, 11, 12):
            value = parameters[i].value
            if value is not None and (not math.isfinite(float(value)) or float(value) <= 0):
                parameters[i].setErrorMessage("Enter a finite value greater than zero.")

    def execute(self, parameters, messages):
        histogram_only = bool(parameters[0].value)
        thermal_path = arcpy.Describe(parameters[1].valueAsText).catalogPath
        optical_path = arcpy.Describe(parameters[2].valueAsText).catalogPath
        boundary = parameters[3].valueAsText
        workspace = parameters[7].valueAsText

        if not histogram_only:
            lower, upper, minimum_area = (float(p.value) for p in parameters[4:7])
            output_dir = parameters[8].valueAsText
            prefix = parameters[9].valueAsText
            area_unit = parameters[10].valueAsText
            multiplier = float(parameters[11].value) if parameters[11].value is not None else DEFAULT_THRESHOLD
            window_ft = float(parameters[12].value) if parameters[12].value is not None else DEFAULT_WINDOW_FT
            if not 0 <= lower < upper <= 255:
                raise ValueError("Use optical bounds satisfying 0 ≤ lower < upper ≤ 255.")
            if any(not math.isfinite(v) or v <= 0 for v in (minimum_area, multiplier, window_ft)):
                raise ValueError("Minimum area, threshold multiplier, and window size must be finite and positive.")
            if area_unit not in AREA_UNITS:
                raise ValueError("Choose a supported polygon area unit.")
            if not prefix or any(c in prefix for c in '<>:"/\\|?*') or prefix in (".", ".."):
                raise ValueError("Enter an output filename prefix without directory separators or reserved characters.")
            final_output = os.path.join(output_dir, f"{prefix}_delaminations_final.shp")

        source = arcpy.Raster(thermal_path)
        reference = source.spatialReference
        if reference.type != "Projected":
            raise ValueError("Use a thermal raster with a projected coordinate system.")
        meters_per_unit = float(reference.metersPerUnit)
        if not math.isfinite(meters_per_unit) or meters_per_unit <= 0:
            raise ValueError("The thermal coordinate system must have valid linear units.")
        native_cell = CELL_SIZE_M / meters_per_unit
        thermal_band = 1 if source.bandCount <= 2 else 2
        arcpy.AddMessage(f"Reference CRS {reference.name}. Analysis cell size {CELL_SIZE_M:g} m.")

        checkout = arcpy.CheckExtension("Spatial") != "CheckedOut"
        if checkout and arcpy.CheckOutExtension("Spatial") != "CheckedOut":
            raise RuntimeError("The Spatial Analyst extension is required.")
        try:
            with TemporaryDirectory(prefix="delamination_", dir=workspace, ignore_cleanup_errors=True) as work:
                with arcpy.EnvManager(workspace=work, scratchWorkspace=work, overwriteOutput=True,
                                      outputCoordinateSystem=reference):
                    thermal = _prepare_band(thermal_path, thermal_band, boundary, reference, native_cell,
                                            work, "thermal")
                    with arcpy.EnvManager(snapRaster=thermal, cellSize=thermal, extent=thermal.extent):
                        optical = _prepare_band(optical_path, 3, boundary, reference, native_cell,
                                                work, "optical")
                        optical = FocalStatistics(optical, NbrRectangle(3, 3, "CELL"), "MEDIAN", "DATA")
                        if histogram_only:
                            _show_histogram(optical)
                            return
                        window = window_ft * FT_TO_M / meters_per_unit
                        if window / thermal.meanCellWidth < 3:
                            arcpy.AddWarning("The focal window is less than three analysis cells wide.")
                        with arcpy.EnvManager(mask=boundary):
                            findings = _detect(thermal, optical, window, multiplier, lower, upper)
                            _polygonize(findings, work, final_output, reference, area_unit, minimum_area)
        finally:
            if checkout:
                arcpy.CheckInExtension("Spatial")

        arcpy.SetParameterAsText("out_delamination_polygons", final_output)
        count = arcpy.management.GetCount(final_output).getOutput(0)
        arcpy.AddMessage(f"Detected {count} candidate delamination polygons. Output saved to {final_output}")
