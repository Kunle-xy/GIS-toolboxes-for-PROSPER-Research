"""ArcGIS Pro toolbox for IowaDOT rut depth and severity mapping."""

# Rut detection adapted from Kunle Oguntoye's RUT-IOWADOT toolbox and web detector.

import json
import os

import arcpy
import numpy as np
from scipy.ndimage import gaussian_filter
from shapely.geometry import LineString, box
from shapely.geometry.polygon import orient
from shapely.ops import unary_union
from shapely.wkb import loads as load_wkb
import rasterio
from rasterio.transform import rowcol

# Plotly for interactive, hoverable charts embedded in HTML
import plotly.graph_objects as go
import plotly.io as pio
from plotly.offline import get_plotlyjs
from plotly.subplots import make_subplots

# Conversion factors
METERS_PER_INCH = 0.0254
M2_TO_FT2 = 10.7639
HORIZONTAL = "Horizontal (east-west)"
VERTICAL = "Vertical (north-south)"
MIN_POINTS_BETWEEN = 10
DEFAULT_GAUSSIAN_SIGMA = 5.0
SEVERITY_COLORS = {"LOW": (46, 125, 50), "MEDIUM": (246, 139, 31), "HIGH": (198, 40, 40)}


def smooth_dem(elevations, sigma):
    """Smooth valid elevations with normalized weights and retain NoData cells."""
    valid = np.isfinite(elevations)
    values = gaussian_filter(np.where(valid, elevations, 0.0), sigma, mode="nearest")
    weights = gaussian_filter(valid.astype(float), sigma, mode="nearest")
    return np.divide(values, weights, out=np.full(values.shape, np.nan), where=valid & (weights > 0))


def detect_ruts_along_line(depths, min_points_between=MIN_POINTS_BETWEEN):
    """Return shoulder and valley indices with IowaDOT depth and severity."""
    depths = np.asarray(depths, dtype=float)
    detections = []

    def record(left, valley, right, terminal=False):
        if not left < valley < right or right - left - 1 <= min_points_between:
            return False
        left_height, right_height = depths[[left, right]] - depths[valley]
        if min(left_height, right_height) < 0.1 * max(left_height, right_height):
            return False
        depth = min(left_height, right_height) if terminal else (left_height + right_height) / 2
        inches = round(float(depth) / METERS_PER_INCH, 10)
        if inches <= 0.5:
            return False
        severity = "LOW" if inches < 1 else "MEDIUM" if inches <= 3 else "HIGH"
        detections.append((left, valley, right, inches, severity))
        return True

    valid = np.isfinite(depths)
    boundaries = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    for start, stop in boundaries.reshape(-1, 2):
        if stop - start < min_points_between + 3:
            continue
        peaks = [start]
        was_rising = False
        left = valley = None
        for index in range(start + 1, stop):
            # Repeated raster values do not end a rise or create a new valley.
            if depths[index] == depths[index - 1]:
                continue
            rising = depths[index] > depths[index - 1]
            if rising:
                if not was_rising:
                    valley = index - 1
                    # Capture the left shoulder before a higher right shoulder can replace it.
                    left = max((p for p in peaks if p < valley), key=depths.__getitem__, default=None)
                if depths[index] > depths[peaks[-1]]:
                    peaks[-1] = index
                else:
                    peaks.append(index)
            elif was_rising and left is not None:
                right = max((p for p in peaks if p > valley), key=depths.__getitem__, default=None)
                if right is not None and record(left, valley, right):
                    peaks = [right]
            was_rising = rising

        if was_rising and left is not None:
            right = max((p for p in peaks if p > valley), key=depths.__getitem__, default=None)
            if right is not None:
                record(left, valley, right, terminal=True)

    return detections


def transect_parts(geometry):
    """Yield every linear piece of a polygon intersection."""
    if geometry.is_empty:
        return
    if geometry.geom_type == "LineString":
        yield geometry
    elif geometry.geom_type in ("MultiLineString", "GeometryCollection"):
        for part in geometry.geoms:
            yield from transect_parts(part)


def arcgis_polygon(footprint, spatial_reference_json):
    """Convert a Shapely footprint to a 2D Esri polygon with all its rings."""
    parts = (footprint,) if footprint.geom_type == "Polygon" else footprint.geoms
    rings = []
    for part in parts:
        polygon = orient(part, sign=-1.0)
        for ring in (polygon.exterior, *polygon.interiors):
            rings.append([[x, y] for x, y, *_ in ring.coords])
    return arcpy.AsShape({"rings": rings, "spatialReference": spatial_reference_json}, True)


def write_severity_overlay(segments, spatial_reference, direction):
    """Publish the selected-frequency footprints as a symbolized polygon output."""
    output = arcpy.CreateUniqueName("Rut_Severity", arcpy.env.scratchGDB)
    workspace, name = os.path.split(output)
    arcpy.management.CreateFeatureclass(workspace, name, "POLYGON", spatial_reference=spatial_reference)
    fields = ["Severity", "Depth_In", "Area_Ft2", "Frequency", "Offset_M", "Direction"]
    try:
        wkid = spatial_reference.factoryCode
        spatial_reference_json = ({"wkid": wkid} if wkid else
                                  {"wkt": spatial_reference.exportToString().split(";", 1)[0]})
        arcpy.management.AddField(output, "Severity", "TEXT", field_length=6)
        arcpy.management.AddField(output, "Depth_In", "DOUBLE")
        arcpy.management.AddField(output, "Area_Ft2", "DOUBLE")
        arcpy.management.AddField(output, "Frequency", "LONG")
        arcpy.management.AddField(output, "Offset_M", "DOUBLE")
        arcpy.management.AddField(output, "Direction", "TEXT", field_length=32)
        with arcpy.da.InsertCursor(output, ["SHAPE@", *fields]) as cursor:
            for segment in segments:
                geometry = arcgis_polygon(segment["footprint"], spatial_reference_json)
                cursor.insertRow((
                    geometry, segment["Severity"], segment["Depth, in"], segment["Area, ft²"],
                    segment["Frequency"], segment["offset_m"], direction,
                ))
    except Exception:
        arcpy.management.Delete(output)
        raise

    classes = []
    for severity, color in SEVERITY_COLORS.items():
        classes.append({
            "value": severity,
            "label": severity.title(),
            "symbol": {
                "type": "esriSFS", "style": "esriSFSSolid", "color": [*color, 155],
                "outline": {
                    "type": "esriSLS", "style": "esriSLSSolid", "color": [*color, 255], "width": 1,
                },
            },
        })
    renderer = {"type": "uniqueValue", "field1": "Severity", "uniqueValueInfos": classes}
    arcpy.SetParameterAsText("out_rut_polygons", output)
    arcpy.SetParameterSymbology("out_rut_polygons", "JSONRENDERER=" + json.dumps(renderer))
    arcpy.AddMessage(f"Rutting severity polygons: {output} ({len(segments)} features)")


# --- HTML helpers ---
def html_escape(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

def render_rut_profile(distances, elevations, ruts, title):
    baseline = np.where(np.isfinite(elevations), np.nanmin(elevations), np.nan)
    fig = go.Figure(go.Scatter(
        x=distances, y=baseline, mode="lines", line_width=0, hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=distances, y=elevations, mode="lines", name="Elevation", line_color="#1976d2",
        fill="tonexty", fillcolor="rgba(25,118,210,0.15)",
    ))
    for left, valley, right, inches, severity in ruts:
        color = "#%02x%02x%02x" % SEVERITY_COLORS[severity]
        fig.add_vrect(x0=distances[left], x1=distances[right], fillcolor=color,
                      opacity=0.18, line_width=0, layer="below")
        reference = elevations[valley] + inches * METERS_PER_INCH
        fig.add_trace(go.Scatter(
            x=[distances[left], distances[right]], y=[reference, reference],
            mode="lines", line=dict(color=color, dash="dash"),
            name=f"{severity.title()} depth reference", showlegend=False,
        ))
        indices = [left, valley, right]
        fig.add_trace(go.Scatter(
            x=[distances[i] for i in indices], y=[elevations[i] for i in indices],
            mode="markers", marker=dict(color=color, size=8), showlegend=False,
            name=f"{severity.title()} rut, {inches:.2f} in",
        ))
        fig.add_annotation(x=distances[valley], y=elevations[valley],
                           text=f"{inches:.2f} in", showarrow=True, ay=24, font_color=color)
    fig.update_layout(template="simple_white", xaxis_title="Distance across road (m)",
                      yaxis_title="Elevation (m)", showlegend=False, height=330,
                      margin=dict(l=60, r=20, t=20, b=55))
    plot = pio.to_html(fig, include_plotlyjs=False, full_html=False, config={"responsive": True})
    count = len(ruts)
    return (f'<article class="profile-card"><h3>{html_escape(title)} · '
            f'{count} {"rut" if count == 1 else "ruts"}</h3>{plot}</article>')


def render_summary_chart(rows, pooled_depths=None):
    """Render primary counts and area, or the neighboring-frequency statistics."""
    sevs = list(SEVERITY_COLORS)
    labels = [severity.title() for severity in sevs]
    colors = ["#%02x%02x%02x" % SEVERITY_COLORS[severity] for severity in sevs]
    if pooled_depths is None:
        titles = ("Rut count", "Footprint area (ft²)")
        datasets = (
            {row["Severity"]: [row["Count"]] for row in rows},
            {row["Severity"]: [row["Total Area, ft²"]] for row in rows},
        )
    else:
        titles = ("Mean rut depth (in) ± SD", "Mean footprint area per frequency (ft²) ± SD")
        datasets = (
            pooled_depths,
            {severity: [row["Total Area, ft²"] for row in rows if row["Severity"] == severity]
             for severity in sevs},
        )
    fig = make_subplots(rows=1, cols=2, subplot_titles=titles)
    for column, data in enumerate(datasets, start=1):
        means = [float(np.mean(data[severity])) if data[severity] else None for severity in sevs]
        deviations = [float(np.std(data[severity])) if data[severity] else 0 for severity in sevs]
        fig.add_trace(go.Bar(
            x=labels, y=means, marker_color=colors,
            error_y=dict(array=deviations, visible=pooled_depths is not None),
            texttemplate=("%{y:.0f}", "%{y:.1f}")[column - 1] if pooled_depths is None else None,
            textposition="auto",
        ), row=1, col=column)
    fig.update_layout(template="simple_white", showlegend=False, height=320,
                      margin=dict(l=50, r=30, t=50, b=45))
    return pio.to_html(fig, include_plotlyjs=False, full_html=False, config={"responsive": True})


# --- Rutting Tool ---
class RuttingPolygonTool(object):
    def __init__(self):
        self.label = "Rutting Severity Detector"
        self.description = (
            "Detects and visualizes rutting severity along sampled lines within a polygon using a DEM, "
            "with optional neighbor frequency study."
        )

    def getParameterInfo(self):
        params = []
        p0 = arcpy.Parameter(
            displayName="Input Polygon Feature",
            name="in_polygon",
            datatype="GPFeatureLayer",
            parameterType="Required",
            direction="Input"
        )
        p0.filter.list = ["Polygon"]
        p1 = arcpy.Parameter(
            displayName="DEM Raster File",
            name="dem_path",
            datatype="DERasterDataset",
            parameterType="Required",
            direction="Input"
        )
        p2 = arcpy.Parameter(
            displayName="Sampling Frequency per 100 pixels",
            name="sampling_frequency",
            datatype="GPLong",
            parameterType="Required",
            direction="Input"
        )
        p2.value = 10
        p3 = arcpy.Parameter(
            displayName="Transect Spacing (meters)",
            name="line_interval",
            datatype="GPDouble",
            parameterType="Required",
            direction="Input"
        )
        p3.value = 0.1
        p4 = arcpy.Parameter(
            displayName="Try Neighboring Sampling Frequencies",
            name="neighbor_eval",
            datatype="GPBoolean",
            parameterType="Optional",
            direction="Input"
        )
        p4.value = False
        p5 = arcpy.Parameter(
            displayName="Neighbor Range, plus or minus",
            name="neighbor_range",
            datatype="GPLong",
            parameterType="Optional",
            direction="Input"
        )
        p5.value = 2
        p5.enabled = False
        p6 = arcpy.Parameter(
            displayName="Output Plot, HTML",
            name="output_html",
            datatype="DEFile",
            parameterType="Required",
            direction="Output"
        )
        p6.filter.list = ["html"]
        p7 = arcpy.Parameter(
            displayName="DEM Gaussian Sigma (pixels, 0 disables smoothing)",
            name="sigma_samples",
            datatype="GPDouble",
            parameterType="Optional",
            direction="Input"
        )
        p7.value = DEFAULT_GAUSSIAN_SIGMA
        direction = arcpy.Parameter(
            displayName="Road Direction of Travel",
            name="transect_direction", datatype="GPString",
            parameterType="Required", direction="Input",
        )
        direction.filter.type = "ValueList"
        direction.filter.list = [HORIZONTAL, VERTICAL]
        direction.value = HORIZONTAL
        params.extend([p0, p1, p2, p3, p4, p5, p6, p7, direction])
        params.append(arcpy.Parameter(
            displayName="Output Rutting Severity Polygons",
            name="out_rut_polygons", datatype="DEFeatureClass",
            parameterType="Derived", direction="Output",
        ))
        return params

    def isLicensed(self):
        return True

    def updateParameters(self, parameters):
        parameters[5].enabled = (parameters[4].valueAsText or "").lower() == "true"
        if parameters[6].valueAsText and not parameters[6].valueAsText.lower().endswith(".html"):
            parameters[6].value = parameters[6].valueAsText + ".html"
        return

    def updateMessages(self, parameters):
        if parameters[0].valueAsText:
            desc = arcpy.Describe(parameters[0].valueAsText)
            if getattr(desc, "shapeType", None) != "Polygon":
                parameters[0].setErrorMessage("Input feature must be a polygon.")
        if parameters[1].valueAsText:
            if not arcpy.Exists(parameters[1].valueAsText):
                parameters[1].setErrorMessage("DEM dataset does not exist.")
        if parameters[2].value is not None and int(parameters[2].value) <= 0:
            parameters[2].setErrorMessage("Sampling frequency per 100 pixels must be greater than zero.")
        if parameters[3].value is not None and float(parameters[3].value) <= 0:
            parameters[3].setErrorMessage("Line interval must be greater than zero.")
        if parameters[5].enabled and parameters[5].value is not None and int(parameters[5].value) < 1:
            parameters[5].setWarningMessage("Neighbor range is less than one, it will be clamped to one at run time.")
        if parameters[6].valueAsText:
            outp = parameters[6].valueAsText
            if not outp.lower().endswith(".html"):
                parameters[6].setErrorMessage("Output must end with .html")
            out_dir = os.path.dirname(outp)
            if out_dir and not out_dir == '' and not os.path.exists(out_dir):
                parameters[6].setErrorMessage("Output directory does not exist.")
        if parameters[7].value is not None and float(parameters[7].value) < 0:
            parameters[7].setErrorMessage("Smooth Sigma must be greater than or equal to zero.")

    def execute(self, parameters, messages):
        try:
            arcpy.AddMessage("Starting Rutting Severity Detection for Polygon...")
            in_polygon = parameters[0].valueAsText
            dem_path = parameters[1].valueAsText
            sampling_frequency = int(parameters[2].valueAsText)
            line_interval = float(parameters[3].valueAsText)
            neighbor_eval = (parameters[4].valueAsText or "").lower() == "true"
            neighbor_range = int(parameters[5].value) if parameters[5].value is not None else 2
            neighbor_range = max(1, neighbor_range)
            output_html = parameters[6].valueAsText
            sigma_samples = float(parameters[7].valueAsText or DEFAULT_GAUSSIAN_SIGMA)
            road_direction = parameters[8].valueAsText
            if road_direction not in (HORIZONTAL, VERTICAL):
                raise ValueError("Choose a horizontal or vertical road direction.")
            # The selected axis follows travel. Rut profiles cross that axis.
            horizontal = road_direction == VERTICAL
            direction = HORIZONTAL if horizontal else VERTICAL
            fixed_axis = "Y" if horizontal else "X"
            arcpy.AddMessage(f"Road direction: {road_direction}. Cross-road transects: {direction}.")
            if (not np.isfinite([line_interval, sigma_samples]).all()
                    or sampling_frequency <= 0 or line_interval <= 0 or sigma_samples < 0):
                raise ValueError("Check the sampling interval, frequency, and Gaussian sigma.")

            if neighbor_eval:
                start_f = max(1, sampling_frequency - neighbor_range)
                end_f = sampling_frequency + neighbor_range
                frequencies = list(range(start_f, end_f + 1))
            else:
                frequencies = [sampling_frequency]

            poly_srs = arcpy.Describe(in_polygon).spatialReference
            if poly_srs.type == "Unknown":
                raise ValueError("Define the input polygon's coordinate system before running the tool.")

            dem_path = arcpy.Describe(dem_path).catalogPath
            with rasterio.open(dem_path) as src:
                if src.crs is None or not src.crs.is_projected:
                    raise ValueError("Use a DEM with a projected coordinate system.")
                band1 = src.read(1, masked=True).astype(float).filled(np.nan)
                band1[(band1 == -32767) | ~np.isfinite(band1)] = np.nan
                if sigma_samples > 0:
                    band1 = smooth_dem(band1, sigma_samples)
                transform = src.transform
                dem_crs = src.crs

            dem_srs = arcpy.SpatialReference()
            dem_srs.loadFromString(dem_crs.to_wkt(version="WKT1_ESRI"))
            meters_per_unit = float(dem_srs.metersPerUnit)
            if not np.isfinite(meters_per_unit) or meters_per_unit <= 0:
                raise ValueError("The DEM coordinate system must have valid linear units.")
            # One pixel step measured along the selected map axis, including rotated grids.
            inverse = ~transform
            pixels_per_unit = (np.hypot(inverse.a, inverse.d) if horizontal
                               else np.hypot(inverse.b, inverse.e))
            pixel_size_m = meters_per_unit / pixels_per_unit
            height, width = band1.shape

            transformations = arcpy.ListTransformations(poly_srs, dem_srs) if poly_srs != dem_srs else []
            polygons = []
            with arcpy.da.SearchCursor(in_polygon, ["SHAPE@"]) as cursor:
                for (geometry,) in cursor:
                    if geometry is None or geometry.pointCount == 0:
                        continue
                    if poly_srs != dem_srs:
                        geometry = (geometry.projectAs(dem_srs, transformations[0])
                                    if transformations else geometry.projectAs(dem_srs))
                    polygons.append(load_wkb(bytes(geometry.WKB)))
            if not polygons:
                raise ValueError("The input contains no polygon features to analyze.")
            polygon = unary_union(polygons)
            if polygon.is_empty or polygon.area <= 0:
                raise ValueError("The input polygon must have a positive area.")

            min_x, min_y, max_x, max_y = polygon.bounds
            offset_min, offset_max = (min_y, max_y) if horizontal else (min_x, max_x)
            interval_units = line_interval / meters_per_unit
            area_to_ft2 = meters_per_unit ** 2 * M2_TO_FT2
            polygon_area_ft2 = polygon.area * area_to_ft2

            elevation_plots = []
            primary_segments = []
            neighbor_summary_rows = []
            pooled_depths = {severity: [] for severity in SEVERITY_COLORS}

            for f in frequencies:
                dx = (100.0 * pixel_size_m) / f
                freq_segments = []
                for strip_start in np.arange(offset_min, offset_max, interval_units):
                    strip_end = min(strip_start + interval_units, offset_max)
                    offset = (strip_start + strip_end) / 2
                    endpoints = ([(min_x, offset), (max_x, offset)] if horizontal
                                 else [(offset, min_y), (offset, max_y)])
                    intersection = polygon.intersection(LineString(endpoints))

                    for line in transect_parts(intersection):
                        length_m = line.length * meters_per_unit
                        dists = np.arange(0.0, length_m, dx)
                        if dists.size < MIN_POINTS_BETWEEN + 3:
                            continue
                        points = [line.interpolate(d / meters_per_unit) for d in dists]
                        rows, cols = rowcol(transform, [p.x for p in points], [p.y for p in points])
                        rows, cols = np.asarray(rows), np.asarray(cols)
                        in_bounds = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
                        depths = np.full(len(dists), np.nan)
                        depths[in_bounds] = band1[rows[in_bounds], cols[in_bounds]]
                        detections = detect_ruts_along_line(depths)
                        plotted_ruts = []
                        for left, valley, right, inches, severity in detections:
                            first, last = points[left], points[right]
                            if horizontal:
                                rectangle = box(min(first.x, last.x), strip_start,
                                                max(first.x, last.x), strip_end)
                            else:
                                rectangle = box(strip_start, min(first.y, last.y),
                                                strip_end, max(first.y, last.y))
                            footprint = rectangle.intersection(polygon)
                            if footprint.geom_type == "GeometryCollection":
                                footprint = unary_union([part for part in footprint.geoms if part.area > 0])
                            if footprint.area <= 0:
                                continue
                            freq_segments.append({
                                "offset_m": float(offset * meters_per_unit),
                                "Depth, in": inches,
                                "Area, ft²": footprint.area * area_to_ft2,
                                "Severity": severity,
                                "Frequency": f,
                                "footprint": footprint if f == sampling_frequency else None,
                            })

                            if f == sampling_frequency:
                                plotted_ruts.append((left, valley, right, inches, severity))

                        if plotted_ruts:
                            elevation_plots.append((dists, depths, plotted_ruts, offset * meters_per_unit))

                if f == sampling_frequency:
                    primary_segments = freq_segments

                for sev in SEVERITY_COLORS:
                    items = [r for r in freq_segments if r["Severity"] == sev]
                    depths_arr = np.array([r["Depth, in"] for r in items], dtype=float) if items else np.array([])
                    areas_arr = np.array([r["Area, ft²"] for r in items], dtype=float) if items else np.array([])
                    if neighbor_eval:
                        pooled_depths[sev].extend(depths_arr.tolist())
                    row = {
                        "Frequency": int(f),
                        "Severity": sev,
                        "Count": int(len(items)),
                        "Mean Depth, in": float(np.nanmean(depths_arr)) if depths_arr.size else np.nan,
                        "Std Depth, in": float(np.nanstd(depths_arr)) if depths_arr.size else np.nan,
                        "Mean Area, ft²": float(np.nanmean(areas_arr)) if areas_arr.size else np.nan,
                        "Std Area, ft²": float(np.nanstd(areas_arr)) if areas_arr.size else np.nan,
                        "Total Area, ft²": float(np.nansum(areas_arr)) if areas_arr.size else 0.0
                    }
                    neighbor_summary_rows.append(row)

            if len(elevation_plots) > 20:
                indices = np.linspace(0, len(elevation_plots) - 1, 20, dtype=int)
                elevation_plots = [elevation_plots[i] for i in indices]

            # --- HTML report ---
            html_parts = []
            html_parts.append("<!DOCTYPE html>")
            html_parts.append("<html><head><meta charset='utf-8'><title>Rutting Severity Report</title>")
            html_parts.append("""
                <meta name="viewport" content="width=device-width, initial-scale=1">
                <style>
                    body {font: 15px Arial,sans-serif; margin: 24px; background: #fafafa; color: #222}
                    h1 {margin-bottom: 6px}
                    h2 {margin-top: 28px}
                    .meta {color: #555; font-size: 13px}
                    table {border-collapse: collapse; width: 100%; background: white}
                    th, td {border: 1px solid #ddd; padding: 8px 12px; text-align: left}
                    th, .totals-row {background: #f0f2f4; font-weight: bold}
                    .summary-band {display: grid; grid-template-columns: 2fr 1fr; gap: 16px}
                    .profiles-grid {display: grid; grid-template-columns: repeat(
                        auto-fit, minmax(min(100%, 460px), 1fr)); gap: 16px}
                    .profile-card, .reference {min-width: 0; padding: 12px; background: white;
                        border: 1px solid #ddd; border-radius: 8px}
                    .profile-card h3, .reference h3 {margin: 0 0 8px; font-size: 15px}
                    .table-wrap {overflow-x: auto}
                    @media (max-width: 720px) {.summary-band {grid-template-columns: 1fr}}
                </style>
            """)
            html_parts.append(f"<script>{get_plotlyjs()}</script></head><body>")
            html_parts.append("<h1>Rutting Severity Report</h1>")

            html_parts.append(
                f'<p class="meta">Road direction {road_direction}. Cross-road transects {direction} '
                f"at {sampling_frequency} samples per 100 pixels. "
                f"Study area {polygon_area_ft2:.2f} ft². DEM elevations are assumed to be in meters.</p>"
                f'<p class="meta">DEM Gaussian sigma {sigma_samples:g} pixels (0 disables smoothing).</p>'
            )
            html_parts.append(
                "<h2>Severity at the selected frequency</h2>"
                '<div class="summary-band"><div class="table-wrap">'
                "<table><tr><th>Severity</th><th>Count</th><th>Area (ft²)</th>"
                "<th>Density (% of study area)</th></tr>"
            )
            primary_rows = [row for row in neighbor_summary_rows if row["Frequency"] == sampling_frequency]
            for row in primary_rows:
                area = row["Total Area, ft²"]
                density = 100 * area / polygon_area_ft2
                severity = row["Severity"]
                color = "#%02x%02x%02x" % SEVERITY_COLORS[severity]
                html_parts.append(
                    f'<tr><th scope="row" style="color:{color}">{severity.title()}</th>'
                    f"<td>{row['Count']}</td>"
                    f"<td>{area:.2f}</td><td>{density:.2f}%</td></tr>"
                )
            total_area = sum(row["Total Area, ft²"] for row in primary_rows)
            html_parts.append(
                f'<tr class="totals-row"><td>Total</td><td>{len(primary_segments)}</td>'
                f"<td>{total_area:.2f}</td><td>{100 * total_area / polygon_area_ft2:.2f}%</td>"
                '</tr></table></div><aside class="reference"><h3>Rut severity by depth</h3>'
                "<ul><li>Low: over 0.5 in and under 1 in</li><li>Medium: 1–3 in</li>"
                "<li>High: over 3 in</li></ul></aside></div>"
            )
            html_parts.append("<h2>Count and Area by Severity</h2>")
            html_parts.append(render_summary_chart(primary_rows))
            if neighbor_eval:
                html_parts.append("<h2>Neighbor Frequency Summary</h2>")
                html_parts.append(render_summary_chart(neighbor_summary_rows, pooled_depths))
                cols = ["Frequency", "Severity", "Count", "Mean Depth, in", "Std Depth, in",
                        "Mean Area, ft²", "Std Area, ft²", "Total Area, ft²"]
                html_parts.append('<div class="table-wrap"><table><tr>' + "".join(f"<th>{c}</th>" for c in cols) + "</tr>")
                for row in neighbor_summary_rows:
                    cells = [("—" if np.isnan(value) else f"{value:.3f}")
                             if isinstance(value, float) else html_escape(value)
                             for value in (row[col] for col in cols)]
                    html_parts.append("<tr>" + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>")
                html_parts.append("</table></div>")

            if elevation_plots:
                html_parts.append(f"<h2>Cross-road profiles with ruts ({len(elevation_plots)} shown)</h2>")
                html_parts.append('<div class="profiles-grid">')
                for distances, elevations, ruts, offset in elevation_plots:
                    html_parts.append(render_rut_profile(
                        distances, elevations, ruts, title=f"Transect {fixed_axis} = {offset:.2f} m",
                    ))
                html_parts.append("</div>")
            else:
                html_parts.append("<h2>Cross-road Profiles</h2><p>No rut profiles to display at the selected frequency.</p>")

            html_parts.append("<h2>Detected Ruts</h2>")
            if primary_segments:
                html_parts.append(
                    f'<div class="table-wrap"><table><tr><th>Transect {fixed_axis} (m)</th><th>Depth (in)</th>'
                    "<th>Estimated Area (ft²)</th><th>Severity</th><th>Frequency</th></tr>"
                )
                for segment in primary_segments:
                    html_parts.append(
                        f"<tr><td>{segment['offset_m']:.4f}</td><td>{segment['Depth, in']:.4f}</td>"
                        f"<td>{segment['Area, ft²']:.4f}</td><td>{segment['Severity']}</td>"
                        f"<td>{segment['Frequency']}</td></tr>"
                    )
                html_parts.append("</table></div>")
            else:
                html_parts.append("<p>No ruts detected at the selected frequency.</p>")

            html_parts.append("</body></html>")

            with open(output_html, "w", encoding="utf-8") as f:
                f.write("\n".join(html_parts))

            write_severity_overlay(primary_segments, dem_srs, direction)
            arcpy.AddMessage(f"Report saved to {output_html}")
            arcpy.AddMessage("Rutting severity detection complete.")

        except Exception as e:
            arcpy.AddError(str(e))
            raise

# --- Toolbox ---
class Toolbox(object):
    def __init__(self):
        self.label = "Rutting Detection Toolbox"
        self.alias = "rutting"
        self.tools = [RuttingPolygonTool]
