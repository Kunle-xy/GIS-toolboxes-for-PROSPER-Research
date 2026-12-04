import json
import os

import arcpy
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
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

# Conversion factors
M_TO_IN = 39.3701
M2_TO_FT2 = 10.7639
HORIZONTAL = "Horizontal (east-west)"
VERTICAL = "Vertical (north-south)"
DEFAULT_SIGMA = 3.0
DEFAULT_MIN_DROP = 0.25
DEFAULT_MIN_WAVELENGTH = 0.2
DEFAULT_MAX_WAVELENGTH = 2.0

def detect_corrugations_trend(
    section, depth_m, dx_m, sigma_samples=3.0, min_drop_in=0.25,
    min_wavelength_m=0.2, max_wavelength_m=2.0,
):
    """Classify crest-to-valley drops on uninterrupted runs of DEM samples."""
    section = np.asarray(section, dtype=int)
    depths = np.asarray(depth_m, dtype=float)
    if len(section) != len(depths):
        raise ValueError("Section and elevation arrays must have equal lengths.")
    if not np.isfinite(dx_m) or dx_m <= 0:
        raise ValueError("Sample spacing must be positive and finite.")

    smoothed = depths.copy()
    amplitude = np.zeros(len(depths))
    severity = np.full(len(depths), "NO CORRUGATION", dtype=object)
    peaks, valleys = [], []
    samples_per_wave = min_wavelength_m / dx_m
    sigma = min(sigma_samples, max(0.5, 0.25 * samples_per_wave))
    min_distance = max(2, round(samples_per_wave))
    prominence = max(1e-6, 0.3 * min_drop_in / M_TO_IN)

    # Keep gaps in the plot and prevent peak pairing across missing data.
    valid = np.isfinite(depths)
    starts = np.flatnonzero(valid & ~np.r_[False, valid[:-1]]) if len(valid) else []
    stops = np.flatnonzero(valid & ~np.r_[valid[1:], False]) + 1 if len(valid) else []
    for start, stop in zip(starts, stops):
        if stop - start < 5:
            continue
        profile = depths[start:stop]
        indices = np.arange(len(profile))
        slope, intercept = np.polyfit(indices, profile, 1)
        baseline = slope * indices + intercept
        if sigma > 0:
            smoothed[start:stop] = gaussian_filter1d(profile, sigma, mode="nearest", truncate=3.0)
            residual = gaussian_filter1d(profile - baseline, sigma, mode="nearest", truncate=3.0)
        else:
            residual = profile - baseline

        crest_indices = find_peaks(residual, distance=min_distance, prominence=prominence)[0] + start
        valley_indices = find_peaks(-residual, distance=min_distance, prominence=prominence)[0] + start
        peaks.extend((int(i), float(smoothed[i])) for i in crest_indices)
        valleys.extend((int(i), float(smoothed[i])) for i in valley_indices)

        for left, right in zip(crest_indices[:-1], crest_indices[1:]):
            span = right - left
            wavelength = span * dx_m
            if not min_wavelength_m <= wavelength <= max_wavelength_m:
                continue
            interior = valley_indices[np.searchsorted(valley_indices, left, side="right"):
                                      np.searchsorted(valley_indices, right)]
            if not interior.size:
                continue
            valley = interior[np.argmin(smoothed[interior])]
            fraction = (valley - left) / span
            crest = smoothed[left] + fraction * (smoothed[right] - smoothed[left])
            drop = (crest - smoothed[valley]) * M_TO_IN
            if drop < min_drop_in:
                continue

            label = "LOW" if drop < 1.0 else "MEDIUM" if drop < 3.0 else "HIGH"
            affected = np.arange(left, right + 1)
            affected = affected[amplitude[affected] < drop]
            amplitude[affected] = drop
            severity[affected] = label

    return pd.DataFrame({
        "section": section, "depth_m": depths, "drop_in": amplitude, "severity": severity,
    }), smoothed, peaks, valleys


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
    output = arcpy.CreateUniqueName("Corrugation_Severity", arcpy.env.scratchGDB)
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
    for severity, color in (
        ("LOW", [46, 125, 50]),
        ("MEDIUM", [246, 139, 31]),
        ("HIGH", [198, 40, 40]),
    ):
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
    arcpy.SetParameterAsText("out_corrugation_polygons", output)
    arcpy.SetParameterSymbology("out_corrugation_polygons", "JSONRENDERER=" + json.dumps(renderer))
    arcpy.AddMessage(f"Corrugation severity polygons: {output} ({len(segments)} features)")


# --- HTML helpers ---
def html_escape(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

# interactive profile with hover, peak, and valley arrows
def render_profile_plotly_html(sections, depth_vals, smoothed_vals, severity_labels, peaks, valleys, title_suffix=""):
    sev_order = ["NO CORRUGATION", "LOW", "MEDIUM", "HIGH"]
    sev_to_num = {s: i for i, s in enumerate(sev_order)}
    sev_num = [sev_to_num.get(s, 0) for s in severity_labels]

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=sections,
        y=depth_vals,
        mode="lines",
        name="Original",
        opacity=0.35,
        hovertemplate="Section, %{x}<br>Elevation raw, %{y:.6f} m<extra></extra>"
    ))

    fig.add_trace(go.Scatter(
        x=sections,
        y=smoothed_vals,
        mode="lines",
        name="Smoothed",
        line=dict(width=2),
        hovertemplate="Section, %{x}<br>Elevation smoothed, %{y:.6f} m<extra></extra>"
    ))

    fig.add_trace(go.Scatter(
        x=sections,
        y=sev_num,
        mode="lines",
        name="Severity",
        line=dict(width=2, dash="dash"),
        yaxis="y2",
        hovertemplate="Section, %{x}<br>Severity, %{text}<extra></extra>",
        text=severity_labels
    ))

    # Add arrows at peaks
    for peak_idx, peak_val in peaks:
        fig.add_annotation(
            x=sections[peak_idx],
            y=peak_val,
            xref="x",
            yref="y",
            showarrow=True,
            arrowhead=2,
            arrowsize=1,
            arrowwidth=2,
            arrowcolor="red",
            ax=0,
            ay=-30,  # Position arrow above the peak
            text="Peak",
            font=dict(size=10, color="red"),
            align="center",
            standoff=10
        )

    # Add arrows at valleys
    for valley_idx, valley_val in valleys:
        fig.add_annotation(
            x=sections[valley_idx],
            y=valley_val,
            xref="x",
            yref="y",
            showarrow=True,
            arrowhead=2,
            arrowsize=1,
            arrowwidth=2,
            arrowcolor="blue",
            ax=0,
            ay=30,  # Position arrow below the valley
            text="Valley",
            font=dict(size=10, color="blue"),
            align="center",
            standoff=10
        )

    fig.update_layout(
        title=f"Depth Profile with Corrugation Severity {title_suffix}",
        template="plotly_white",
        margin=dict(l=60, r=60, t=60, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        xaxis=dict(title="Section index"),
        yaxis=dict(title="Elevation, meters"),
        yaxis2=dict(
            title="Severity, none, low, medium, high",
            overlaying="y",
            side="right",
            range=[-0.5, 3.5],
            tickmode="array",
            tickvals=[0, 1, 2, 3],
            ticktext=["None", "Low", "Medium", "High"]
        )
    )

    return pio.to_html(fig, include_plotlyjs=False, full_html=False)

# interactive severity total area band with hover
def render_area_mean_std_band_plotly_html(neighbor_summary_rows):
    sev_order = ["LOW", "MEDIUM", "HIGH"]
    pretty = {"LOW": "Low", "MEDIUM": "Medium", "HIGH": "High"}

    vals = {s: [] for s in sev_order}
    for r in neighbor_summary_rows:
        s = r.get("Severity")
        a = r.get("Total Area, ft²")
        if s in vals and a is not None and np.isfinite(a):
            vals[s].append(float(a))

    means = [float(np.mean(vals[s])) if len(vals[s]) else np.nan for s in sev_order]
    stds  = [float(np.std(vals[s]))  if len(vals[s]) else np.nan for s in sev_order]
    ns    = [int(len(vals[s])) for s in sev_order]

    x = list(range(len(sev_order)))
    fig = go.Figure()

    # bands as error bars around the mean
    fig.add_trace(go.Scatter(
        x=x,
        y=means,
        mode="lines+markers",
        name="Total area",
        error_y=dict(
            type="data",
            array=[s if np.isfinite(s) else 0 for s in stds],
            visible=True
        ),
        hovertemplate=(
            "Severity, %{text}"
            "<br>Mean area, %{y:.2f} ft²"
            "<br>Std, %{customdata:.2f}"
            "<br>n, %{meta}"
            "<extra></extra>"
        ),
        text=[pretty[s] for s in sev_order],
        customdata=stds,
        meta=ns
    ))

    fig.update_layout(
        title="Total area with standard deviation, by severity",
        template="plotly_white",
        margin=dict(l=60, r=60, t=60, b=50),
        xaxis=dict(
            title="Severity",
            tickmode="array",
            tickvals=x,
            ticktext=[pretty[s] for s in sev_order]
        ),
        yaxis=dict(title="Total area, square feet")
    )

    return pio.to_html(fig, include_plotlyjs=False, full_html=False)

# --- Corrugation Tool ---
class CorrugationTool(object):
    def __init__(self):
        self.label = "Corrugation Severity Detector"
        self.description = (
            "Detects and visualizes corrugation severity along sampled lines within a polygon using a DEM, "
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
            displayName="Line Interval, meters",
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
            displayName="Smooth Sigma, samples",
            name="sigma_samples",
            datatype="GPDouble",
            parameterType="Optional",
            direction="Input"
        )
        p7.value = DEFAULT_SIGMA
        direction = arcpy.Parameter(
            displayName="Transect Direction (choose the along-road axis)",
            name="transect_direction", datatype="GPString",
            parameterType="Required", direction="Input",
        )
        direction.filter.type = "ValueList"
        direction.filter.list = [HORIZONTAL, VERTICAL]
        direction.value = HORIZONTAL
        params.extend([p0, p1, p2, p3, p4, p5, p6, p7, direction])
        for name, label, default in (
            ("min_drop_in", "Minimum Drop (inches)", DEFAULT_MIN_DROP),
            ("min_wavelength_m", "Minimum Wavelength (meters)", DEFAULT_MIN_WAVELENGTH),
            ("max_wavelength_m", "Maximum Wavelength (meters)", DEFAULT_MAX_WAVELENGTH),
        ):
            parameter = arcpy.Parameter(
                displayName=label, name=name, datatype="GPDouble",
                parameterType="Required", direction="Input",
            )
            parameter.value = default
            params.append(parameter)
        params.append(arcpy.Parameter(
            displayName="Output Corrugation Severity Polygons",
            name="out_corrugation_polygons", datatype="DEFeatureClass",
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
        for index in (9, 10, 11):
            value = parameters[index].valueAsText
            if value and (not np.isfinite(float(value)) or float(value) <= 0):
                parameters[index].setErrorMessage("Enter a positive, finite value.")
        minimum = parameters[10].valueAsText
        maximum = parameters[11].valueAsText
        if minimum and maximum and float(maximum) < float(minimum):
            parameters[11].setErrorMessage("Maximum wavelength must be at least the minimum wavelength.")

    def execute(self, parameters, messages):
        try:
            arcpy.AddMessage("Starting Corrugation Severity Detection for Polygon...")
            in_polygon = parameters[0].valueAsText
            dem_path = parameters[1].valueAsText
            sampling_frequency = int(parameters[2].valueAsText)
            line_interval = float(parameters[3].valueAsText)
            neighbor_eval = (parameters[4].valueAsText or "").lower() == "true"
            neighbor_range = int(parameters[5].value) if parameters[5].value is not None else 2
            neighbor_range = max(1, neighbor_range)
            output_html = parameters[6].valueAsText
            sigma_samples = float(parameters[7].valueAsText or DEFAULT_SIGMA)
            direction = parameters[8].valueAsText
            horizontal = direction == HORIZONTAL
            fixed_axis = "Y" if horizontal else "X"
            min_drop, min_wave, max_wave = (float(p.valueAsText) for p in parameters[9:12])
            if direction not in (HORIZONTAL, VERTICAL):
                raise ValueError("Choose a horizontal or vertical transect direction.")
            numeric_inputs = (line_interval, sigma_samples, min_drop, min_wave, max_wave)
            if (not np.isfinite(numeric_inputs).all() or sampling_frequency <= 0
                    or line_interval <= 0 or sigma_samples < 0 or min_drop <= 0
                    or min_wave <= 0 or max_wave < min_wave):
                raise ValueError("Check the sampling interval, frequency, sigma, drop, and wavelength settings.")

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
                band1 = src.read(1, masked=True)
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
            severity_levels = ["LOW", "MEDIUM", "HIGH"]

            for f in frequencies:
                dx = (100.0 * pixel_size_m) / f
                if f == sampling_frequency and 2 * dx > min_wave:
                    arcpy.AddWarningMessage(
                        f"At {dx:.4g} m sample spacing, the shortest requested wavelength "
                        "has fewer than two samples per cycle. Finer DEM data or closer "
                        "sampling may be needed."
                    )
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
                        if dists.size < 5:
                            continue
                        points = [line.interpolate(d / meters_per_unit) for d in dists]
                        rows, cols = rowcol(transform, [p.x for p in points], [p.y for p in points])
                        rows, cols = np.asarray(rows), np.asarray(cols)
                        in_bounds = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
                        depths = np.full(len(dists), np.nan)
                        depths[in_bounds] = band1[rows[in_bounds], cols[in_bounds]].astype(float).filled(np.nan)
                        depths[(depths == -32767) | ~np.isfinite(depths)] = np.nan
                        if np.isfinite(depths).sum() < 5:
                            continue

                        sections = np.arange(len(dists))
                        df_result, y_smooth, peaks, valleys = detect_corrugations_trend(
                            sections, depths, dx, sigma_samples, min_drop, min_wave, max_wave,
                        )
                        labels = df_result["severity"].to_numpy()
                        # Break runs before filtering so equal severities across gaps stay separate.
                        breaks = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1, len(labels)]
                        edges = np.r_[0.0, (dists[1:] + dists[:-1]) / 2, min(length_m, dists[-1] + dx / 2)]
                        for start, stop in zip(breaks[:-1], breaks[1:]):
                            severity = labels[start]
                            if severity == "NO CORRUGATION":
                                continue
                            first = line.interpolate(edges[start] / meters_per_unit)
                            last = line.interpolate(edges[stop] / meters_per_unit)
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
                                "Depth, in": float(df_result["drop_in"].iloc[start:stop].max()),
                                "Area, ft²": footprint.area * area_to_ft2,
                                "Severity": severity,
                                "Frequency": f,
                                "footprint": footprint if f == sampling_frequency else None,
                            })

                        if f == sampling_frequency and len(elevation_plots) < 30:
                            elevation_plots.append({
                                "offset_m": float(offset * meters_per_unit),
                                "sections": sections.tolist(),
                                "depths": depths.tolist(),
                                "smoothed": y_smooth.tolist(),
                                "severity_labels": labels.tolist(),
                                "peaks": peaks,
                                "valleys": valleys,
                            })

                if f == sampling_frequency:
                    primary_segments = freq_segments

                for sev in severity_levels:
                    items = [r for r in freq_segments if r["Severity"] == sev]
                    depths_arr = np.array([r["Depth, in"] for r in items], dtype=float) if items else np.array([])
                    areas_arr = np.array([r["Area, ft²"] for r in items], dtype=float) if items else np.array([])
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

            # --- HTML report ---
            html_parts = []
            html_parts.append("<!DOCTYPE html>")
            html_parts.append("<html><head><meta charset='utf-8'><title>Corrugation Severity Report</title>")
            html_parts.append("<style>body{font-family:Arial, sans-serif; margin:24px;} h1,h2,h3{color:#333} table{border-collapse:collapse; width:100%; margin-top:12px} th,td{border:1px solid #ccc; padding:6px 8px; text-align:left} th{background:#f0f8ff} .box{padding:12px; border:1px solid #ddd; border-radius:6px; background:#fcfcff; margin:12px 0;} .pill{display:inline-block; margin-right:10px; padding:6px 10px; border-radius:999px; background:#eef2ff; border:1px solid #d0d7ff}</style>")
            html_parts.append(f"<script>{get_plotlyjs()}</script></head><body>")
            html_parts.append("<h1>Corrugation Severity Report</h1>")

            html_parts.append(
                f"<p>{direction} transects at {sampling_frequency} samples per 100 pixels. "
                f"Study area {polygon_area_ft2:.2f} ft². DEM elevations are assumed to be in meters.</p>"
                f"<p>Minimum drop {min_drop:g} in. Wavelength {min_wave:g}–{max_wave:g} m. "
                "Low &lt; 1 in, Medium ≥ 1 and &lt; 3 in, High ≥ 3 in.</p>"
            )
            html_parts.append(
                "<h2>Severity at the selected frequency</h2>"
                "<table><tr><th>Severity</th><th>Segments</th><th>Estimated Area (ft²)</th>"
                "<th>Density (% of study area)</th></tr>"
            )
            for row in neighbor_summary_rows:
                if row["Frequency"] != sampling_frequency:
                    continue
                area = row["Total Area, ft²"]
                density = 100 * area / polygon_area_ft2
                html_parts.append(
                    f"<tr><td>{row['Severity']}</td><td>{row['Count']}</td>"
                    f"<td>{area:.2f}</td><td>{density:.2f}%</td></tr>"
                )
            html_parts.append("</table>")

            # neighbor trial section
            if neighbor_eval:
                html_parts.append("<h2>Neighbor Frequency Summary</h2>")
                if neighbor_summary_rows:
                    cols = ["Frequency", "Severity", "Count", "Mean Depth, in", "Std Depth, in", "Mean Area, ft²", "Std Area, ft²", "Total Area, ft²"]
                    html_parts.append("<table><tr>" + "".join(f"<th>{c}</th>" for c in cols) + "</tr>")
                    for r in neighbor_summary_rows:
                        html_parts.append("<tr>" + "".join(f"<td>{html_escape(r[c])}</td>" for c in cols) + "</tr>")
                    html_parts.append("</table>")
                    # interactive severity plot
                    area_div = render_area_mean_std_band_plotly_html(neighbor_summary_rows)
                    html_parts.append("<h2>Total area with standard deviation, by severity</h2>")
                    html_parts.append(f"<div>{area_div}</div>")
                else:
                    html_parts.append("<p>No corrugations detected in neighbor frequency study.</p>")

            if elevation_plots:
                html_parts.append(f"<h2>Transect Profiles ({len(elevation_plots)} shown, up to 30)</h2>")
                for plot in elevation_plots:
                    title = f"at {fixed_axis} = {plot['offset_m']:.2f} m"
                    html_parts.append(render_profile_plotly_html(
                        plot["sections"], plot["depths"], plot["smoothed"], plot["severity_labels"],
                        plot["peaks"], plot["valleys"], title_suffix=title,
                    ))
            else:
                html_parts.append("<p>No transect profiles with enough valid DEM samples.</p>")

            html_parts.append("<h2>Detected Corrugation Segments</h2>")
            if primary_segments:
                html_parts.append(
                    f"<table><tr><th>Transect {fixed_axis} (m)</th><th>Depth (in)</th>"
                    "<th>Estimated Area (ft²)</th><th>Severity</th><th>Frequency</th></tr>"
                )
                for segment in primary_segments:
                    html_parts.append(
                        f"<tr><td>{segment['offset_m']:.4f}</td><td>{segment['Depth, in']:.4f}</td>"
                        f"<td>{segment['Area, ft²']:.4f}</td><td>{segment['Severity']}</td>"
                        f"<td>{segment['Frequency']}</td></tr>"
                    )
                html_parts.append("</table>")
            else:
                html_parts.append("<p>No corrugations detected at the selected frequency.</p>")

            html_parts.append("</body></html>")

            with open(output_html, "w", encoding="utf-8") as f:
                f.write("\n".join(html_parts))

            write_severity_overlay(primary_segments, dem_srs, direction)
            arcpy.AddMessage(f"Report saved to {output_html}")
            arcpy.AddMessage("Corrugation severity detection complete.")

        except Exception as e:
            arcpy.AddError(str(e))
            raise

# --- Toolbox ---
class Toolbox(object):
    def __init__(self):
        self.label = "Corrugation Detection Toolbox"
        self.alias = "corrugation"
        self.tools = [CorrugationTool]
