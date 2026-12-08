"""ArcGIS crown distress detection and offline HTML reporting."""

import json
import os
from datetime import datetime

import arcpy
import numpy as np
import plotly.graph_objects as go
import rasterio
from plotly.offline import get_plotlyjs
from plotly.subplots import make_subplots
from rasterio.transform import rowcol
from shapely.affinity import rotate
from shapely.geometry import LineString, box
from shapely.geometry.polygon import orient
from shapely.ops import unary_union
from shapely.wkb import loads as load_wkb

FEET_PER_METER = 3.280839895
METERS_PER_INCH = 0.0254
RUT_MAX_FEET = 3.0
RUT_MAX_METERS = RUT_MAX_FEET * 0.3048
COLORS = {"Low": "#2e7d32", "Medium": "#e65100", "High": "#c62828"}
RANK = {None: 0, "Low": 1, "Medium": 2, "High": 3}
RUT_CLASSES = (None, *COLORS)
# Labels and results are also used to render the report's severity matrix.
CROWN_MATRIX = {
    "Inverted (−/+)": ("High", "High", "High", "High"),
    "Over 6%": (None, None, "Low", "Medium"),
    "Over 4% to 6%": (None, "Low", "Medium", "High"),
    "Over 2% to 4%": ("Low", "Medium", "High", "High"),
    "0% to 2%": ("Medium", "High", "High", "High"),
}


def _fit_slope(distances, elevations, indices):
    x, y = distances[indices], elevations[indices]
    slope, intercept = np.polyfit(x - x[0], y - y[0], 1)
    percent = round(float(slope) * 100, 10)
    sign = "+" if percent > 0 else "-" if percent < 0 else "0"
    return percent, sign, y[0] + intercept + slope * (x - x[0])


def _detect_rut_severity(depths, distances):
    """Return the deepest qualifying rut and its original sample indices."""
    valid = np.isfinite(depths)
    boundaries = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    best = (None, 0.0, None)
    for start, stop in boundaries.reshape(-1, 2):
        if stop - start < 3:
            continue
        # Collapse repeated elevations when determining slope reversals.
        indices = np.r_[start, np.flatnonzero(np.diff(depths[start:stop])) + start + 1]
        plateau_ends = np.r_[indices[1:] - 1, stop - 1]
        trends = np.sign(np.diff(depths[indices]))
        turns = np.flatnonzero(np.diff(trends)) + 1
        for left, valley, right in zip(np.r_[0, turns], turns, np.r_[turns[1:], len(indices) - 1]):
            if trends[valley - 1] >= 0:
                continue
            h1 = plateau_ends[left]
            low = (indices[valley] + plateau_ends[valley]) // 2
            h2 = indices[right]
            if distances[h2] - distances[h1] > RUT_MAX_METERS + 1e-9:
                continue
            heights = depths[[h1, h2]] - depths[low]
            if min(heights) < 0.1 * max(heights):
                continue
            inches = round(float(min(heights)) / METERS_PER_INCH, 10)
            if inches > max(0.5, best[1]):
                severity = "High" if inches > 3 else "Medium" if inches >= 1 else "Low"
                best = (severity, inches, (h1, low, h2))
    return best


def _crown_severity(avg_slope_pct, left_sign, right_sign, rut_sev):
    if left_sign == "-" and right_sign == "+":
        band = "Inverted (−/+)"
    elif avg_slope_pct > 6:
        band = "Over 6%"
    elif avg_slope_pct > 4:
        band = "Over 4% to 6%"
    elif avg_slope_pct > 2:
        band = "Over 2% to 4%"
    else:
        band = "0% to 2%"
    return CROWN_MATRIX[band][RUT_CLASSES.index(rut_sev)]


def _analyze_profile(distances, depths):
    valid = np.flatnonzero(np.isfinite(depths))
    if valid.size < 4:
        return None
    peak = int(np.argmax(depths[valid]))
    split = int(np.clip((valid.size // 2 + peak) // 2, 2, max(2, valid.size - 3)))
    left = valid[:split]
    right = valid[split + (valid.size > 4):]
    m_left, s_left, left_fit = _fit_slope(distances, depths, left)
    m_right, s_right, right_fit = _fit_slope(distances, depths, right)
    average = round((abs(m_left) + abs(m_right)) / 2, 10)
    rut, inches, indices = _detect_rut_severity(depths, distances)
    crown = _crown_severity(average, s_left, s_right, rut)
    return dict(distances=distances, depths=depths, reference=valid[split],
                fits=((left, left_fit, m_left), (right, right_fit, m_right)),
                average=average, rut=rut, inches=inches, rut_indices=indices, crown=crown,
                rank=(RANK[crown], RANK[rut], inches))


def _road_angle(polygon):
    corners = np.asarray(polygon.minimum_rotated_rectangle.exterior.coords)[:, :2]
    edges = np.diff(corners, axis=0)
    lengths = np.linalg.norm(edges, axis=1)
    if np.isclose(lengths.min(), lengths.max(), rtol=1e-6, atol=0):
        raise ValueError("Use a road polygon with a distinct long axis to orient cross-road profiles.")
    east, north = edges[np.argmax(lengths)]
    return float(np.degrees(np.arctan2(north, east)) % 180)


def _linear_parts(geometry):
    if geometry.is_empty:
        return
    if geometry.geom_type == "LineString":
        yield geometry
    elif hasattr(geometry, "geoms"):
        for part in geometry.geoms:
            yield from _linear_parts(part)


def _run_frequency(polygon, angle, transform, elevations, meters_per_unit, spacing_m, frequency,
                   keep_profiles):
    origin = polygon.centroid.coords[0][:2]
    road = rotate(polygon, -angle, origin=origin)
    min_x, min_y, max_x, max_y = road.bounds
    spacing = spacing_m / meters_per_unit
    radians = np.deg2rad(angle)
    east, north = -np.sin(radians), np.cos(radians)
    inverse = ~transform
    pixel_m = meters_per_unit / np.hypot(inverse.a * east + inverse.b * north,
                                         inverse.d * east + inverse.e * north)
    step_m = 100 * pixel_m / frequency
    totals = dict.fromkeys(COLORS, 0.0)
    counts = dict.fromkeys(COLORS, 0)
    profiles = []
    segments = []
    height, width = elevations.shape
    for start in np.arange(min_x, max_x, spacing):
        end = min(start + spacing, max_x)
        x = (start + end) / 2
        intersection = road.intersection(LineString([(x, min_y), (x, max_y)]))
        best = None
        for part in _linear_parts(intersection):
            distances = np.arange(0, part.length * meters_per_unit, step_m)
            if distances.size < 4:
                continue
            _, bottom, _, top = part.bounds
            map_line = rotate(LineString([(x, bottom), (x, top)]), angle, origin=origin)
            start_x, start_y = map_line.coords[0]
            offsets = distances / meters_per_unit
            rows, cols = np.asarray(rowcol(transform, start_x + east * offsets, start_y + north * offsets))
            valid = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
            depths = np.full(distances.size, np.nan)
            depths[valid] = elevations[rows[valid], cols[valid]]
            profile = _analyze_profile(distances, depths)
            if profile is not None and (best is None or profile["rank"] > best["rank"]):
                best = profile
        if best is None:
            continue
        crown = best["crown"]
        station = (x - min_x) * meters_per_unit
        if crown:
            length_ft = (end - start) * meters_per_unit * FEET_PER_METER
            totals[crown] += length_ft
            counts[crown] += 1
            if keep_profiles:
                strip = road.intersection(box(start, min_y, end, max_y))
                if strip.geom_type == "GeometryCollection":
                    strip = unary_union([part for part in strip.geoms if part.area > 0])
                segments.append((rotate(strip, angle, origin=origin), crown, length_ft, station,
                                 frequency, best["average"], best["rut"], best["inches"]))
        if keep_profiles:
            best["station"] = station
            profiles.append(best)
    profiles.sort(key=lambda p: p["rank"], reverse=True)
    length_ft = (max_x - min_x) * meters_per_unit * FEET_PER_METER
    return totals, counts, profiles[:20], length_ft, segments


def _write_severity_overlay(segments, spatial_reference):
    """Publish selected-frequency road strips to the ArcGIS map."""
    output = arcpy.CreateUniqueName("Crown_Severity", arcpy.env.scratchGDB)
    workspace, name = os.path.split(output)
    arcpy.management.CreateFeatureclass(workspace, name, "POLYGON", spatial_reference=spatial_reference)
    fields = [("Severity", "TEXT"), ("Length_Ft", "DOUBLE"), ("Station_M", "DOUBLE"),
              ("Frequency", "LONG"), ("Avg_Slope", "DOUBLE"), ("Rut_Sev", "TEXT"), ("Rut_In", "DOUBLE")]
    try:
        for field, kind in fields:
            arcpy.management.AddField(output, field, kind)
        wkid = spatial_reference.factoryCode
        sr_json = {"wkid": wkid} if wkid else {"wkt": spatial_reference.exportToString().split(";", 1)[0]}
        with arcpy.da.InsertCursor(output, ["SHAPE@", *(field for field, _ in fields)]) as cursor:
            for footprint, *attributes in segments:
                parts = (footprint,) if footprint.geom_type == "Polygon" else footprint.geoms
                rings = []
                for part in parts:
                    polygon = orient(part, sign=-1.0)
                    for ring in (polygon.exterior, *polygon.interiors):
                        rings.append([[x, y] for x, y, *_ in ring.coords])
                shape = arcpy.AsShape({"rings": rings, "spatialReference": sr_json}, True)
                cursor.insertRow((shape, *attributes))
    except Exception:
        arcpy.management.Delete(output)
        raise

    classes = []
    for severity, hex_color in COLORS.items():
        color = [int(hex_color[i:i + 2], 16) for i in (1, 3, 5)]
        classes.append({"value": severity, "label": severity, "symbol": {
            "type": "esriSFS", "style": "esriSFSSolid", "color": [*color, 155],
            "outline": {"type": "esriSLS", "style": "esriSLSSolid", "color": [*color, 255], "width": 1},
        }})
    renderer = {"type": "uniqueValue", "field1": "Severity", "uniqueValueInfos": classes}
    arcpy.SetParameterAsText("out_crown_polygons", output)
    arcpy.SetParameterSymbology("out_crown_polygons", "JSONRENDERER=" + json.dumps(renderer))
    arcpy.AddMessage(f"Crown severity polygons: {output} ({len(segments)} features)")


def _profile_card(profile):
    x, y = profile["distances"], profile["depths"]
    baseline = np.where(np.isfinite(y), np.nanmin(y), np.nan)
    fig = go.Figure(go.Scatter(x=x, y=baseline, mode="lines", line_width=0,
                               showlegend=False, hoverinfo="skip"))
    fig.add_scatter(x=x, y=y, mode="lines", fill="tonexty", line_color="#1976d2",
                    fillcolor="rgba(25,118,210,0.15)", name="Elevation")
    for (indices, fitted, slope), name, color in zip(
        profile["fits"], ("Left", "Right"), ("#2e7d32", "#e65100")
    ):
        fig.add_scatter(x=x[indices], y=fitted, mode="lines", name=f"{name} fit {slope:.2f}%",
                        line=dict(color=color, dash="dash"))
    fig.add_vline(x=x[profile["reference"]], line_dash="dot", line_color="gray")
    if profile["rut"]:
        h1, low, h2 = profile["rut_indices"]
        color = COLORS[profile["rut"]]
        fig.add_vrect(x0=x[h1], x1=x[h2], fillcolor=color, opacity=0.18, line_width=0, layer="below")
        fig.add_scatter(x=x[[h1, low, h2]], y=y[[h1, low, h2]], mode="markers",
                        marker=dict(color=color, size=8),
                        name=f'{profile["rut"]} rut · {profile["inches"]:.2f} in')
    fig.update_layout(template="simple_white", height=310, xaxis_title="Distance across road (m)",
                      yaxis_title="Elevation (m)", legend=dict(orientation="h", y=-0.25),
                      margin=dict(l=60, r=15, t=15, b=65))
    return (
        f'<article><h3>Station {profile["station"]:.2f} m · Crown {profile["crown"] or "None"} · '
        f'Rut {profile["rut"] or "None"}</h3><p class="meta">Average absolute slope '
        f'{profile["average"]:.2f}%</p>{_plot_html(fig)}</article>'
    )


def _plot_html(fig):
    return fig.to_html(full_html=False, include_plotlyjs=False, config={"responsive": True})


def _summary_chart(totals, counts):
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Linear Feet by Severity", "Transect Count by Severity"))
    for column, data, label in ((1, totals, ".1f"), (2, counts, "d")):
        fig.add_bar(x=list(COLORS), y=[data[s] for s in COLORS], marker_color=list(COLORS.values()),
                    text=[format(data[s], label) for s in COLORS], textposition="auto", row=1, col=column)
    fig.update_layout(template="simple_white", showlegend=False, height=320,
                      margin=dict(l=50, r=20, t=45, b=35))
    return _plot_html(fig)


def _neighbor_chart(results):
    lengths = np.array([[totals[s] for s in COLORS] for totals in results.values()])
    deviation = lengths.std(axis=0, ddof=1) if len(lengths) > 1 else np.zeros(len(COLORS))
    fig = go.Figure(go.Bar(x=list(COLORS), y=lengths.mean(axis=0), marker_color=list(COLORS.values()),
                           error_y=dict(array=deviation, visible=True)))
    fig.update_layout(template="simple_white", height=320, yaxis_title="Linear feet (mean ± SD)",
                      margin=dict(l=65, r=20, t=20, b=40))
    frequencies = ", ".join(str(frequency) for frequency in results)
    return f'<h2>Neighbor Frequency Summary</h2><p class="meta">Frequencies {frequencies}</p>{_plot_html(fig)}'


def _html_report(totals, counts, profiles, length_ft, frequency, spacing_m, angle, neighbors):
    summary_rows = []
    for severity, color in COLORS.items():
        feet = totals[severity]
        summary_rows.append(
            f'<tr><th scope="row" style="color:{color}">{severity}</th><td>{feet:.2f}</td>'
            f'<td>{counts[severity]}</td><td>{100 * feet / length_ft:.2f}%</td></tr>'
        )
    total_ft = sum(totals.values())
    matrix_rows = []
    for band, classes in CROWN_MATRIX.items():
        cells = "".join(
            f'<td class="{severity.lower()}">{severity}</td>' if severity else "<td>—</td>"
            for severity in classes
        )
        matrix_rows.append(f'<tr><th scope="row">{band}</th>{cells}</tr>')
    cards = "".join(_profile_card(profile) for profile in profiles) or "<p>No profiles with sufficient DEM samples.</p>"
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Crown Distress Report</title>
<script>{get_plotlyjs()}</script>
<style>
    body {{font: 15px Arial,sans-serif; margin: 24px; color: #222; background: #fafafa}}
    h1 {{margin-bottom: 6px}}
    h2 {{margin-top: 28px}}
    h3 {{font-size: 15px; margin: 0 0 8px}}
    .meta {{font-size: 13px; color: #555}}
    .summary, .profiles {{display: grid; gap: 16px; align-items: start}}
    .summary {{grid-template-columns: minmax(0, 1fr) minmax(0, 1.3fr)}}
    .profiles {{grid-template-columns: repeat(auto-fit, minmax(min(100%, 460px), 1fr))}}
    .table-wrap {{overflow-x: auto}}
    table {{width: 100%; border-collapse: collapse; background: white}}
    caption {{text-align: left; font-weight: bold; margin-bottom: 8px}}
    th, td {{padding: 8px 10px; border: 1px solid #ddd; text-align: left}}
    th, tfoot {{background: #f0f2f4; font-weight: bold}}
    .low {{background: #d0e8ff}} .medium {{background: #ffe0b0}} .high {{background: #ffd0d0}}
    article {{min-width: 0; background: white; border: 1px solid #ddd; border-radius: 8px; padding: 12px}}
    @media (max-width: 840px) {{.summary {{grid-template-columns: 1fr}}}}
</style>
</head>
<body>
<h1>Crown Distress Report</h1>
<p class="meta">Road length {length_ft:.2f} ft · Road axis {angle:.1f}° counterclockwise from grid east ·
    Perpendicular transects spaced {spacing_m:g} m apart · {frequency} samples per 100 pixels ·
    DEM elevations assumed to be in meters</p>
<h2>Summary</h2>
<div class="summary">
    <div class="table-wrap"><table>
        <caption>Distress density by road length</caption>
        <thead><tr><th>Severity</th><th>Linear Feet</th><th>Transects</th><th>Density</th></tr></thead>
        <tbody>{"".join(summary_rows)}</tbody>
        <tfoot><tr><th scope="row">Total</th><td>{total_ft:.2f}</td><td>{sum(counts.values())}</td>
            <td>{100 * total_ft / length_ft:.2f}%</td></tr></tfoot>
    </table></div>
    <div class="table-wrap"><table>
        <caption>Iowa DOT crown severity matrix</caption>
        <thead><tr><th rowspan="2">Average absolute slope</th><th colspan="4">Rut severity</th></tr>
            <tr><th>None</th><th>Low</th><th>Medium</th><th>High</th></tr></thead>
        <tbody>{"".join(matrix_rows)}</tbody>
    </table><p class="meta">Maximum rut shoulder span {RUT_MAX_FEET:g} ft. Rut depth is measured from the lower shoulder.</p></div>
</div>
<h2>Linear Feet and Transects by Severity</h2>
{_summary_chart(totals, counts)}
{_neighbor_chart(neighbors) if neighbors else ""}
<h2>Cross-road Elevation Profiles ({len(profiles)} shown)</h2>
<div class="profiles">{cards}</div>
</body>
</html>"""
class Toolbox(object):
    def __init__(self):
        self.label = "Crown Distress"
        self.alias = "crown_distress"
        self.tools = [CrownDistressSummaryHTML]


class CrownDistressSummaryHTML(object):
    def __init__(self):
        self.label = "Compute Crown Distress and HTML Report"
        self.description = (
            "Sample the DEM perpendicular to the road axis and measure cross slopes and rut depth. "
            "Classify crown distress and summarize linear feet by severity. "
            "Write an interactive HTML report with up to twenty profiles and "
            "optional neighbor frequency sweep that shows mean and std of linear feet by severity"
        )
        self.category = "Raster analysis"

    def getParameterInfo(self):
        in_polygon = arcpy.Parameter(
            displayName="Input polygon feature",
            name="in_polygon",
            datatype="Feature Layer",
            parameterType="Required",
            direction="Input",
        )
        in_dem = arcpy.Parameter(
            displayName="Input DEM raster",
            name="in_dem",
            datatype="DERasterDataset",
            parameterType="Required",
            direction="Input",
        )
        spacing_m = arcpy.Parameter(
            displayName="Line spacing in meters",
            name="line_spacing_m",
            datatype="GPDouble",
            parameterType="Required",
            direction="Input",
        )
        spacing_m.value = 0.2

        freq = arcpy.Parameter(
            displayName="Sampling frequency f per 100 pixels",
            name="frequency",
            datatype="GPLong",
            parameterType="Required",
            direction="Input",
        )
        freq.value = 10

        use_neighbor = arcpy.Parameter(
            displayName="Use neighbor frequency sweep",
            name="use_neighbor_sampling",
            datatype="GPBoolean",
            parameterType="Optional",
            direction="Input",
        )
        use_neighbor.value = False

        freq_range = arcpy.Parameter(
            displayName="Neighbor frequency range, plus or minus",
            name="neighbor_freq_range",
            datatype="GPLong",
            parameterType="Optional",
            direction="Input",
        )
        freq_range.value = 2

        out_html = arcpy.Parameter(
            displayName="Output HTML report",
            name="out_html",
            datatype="DEFile",
            parameterType="Required",
            direction="Output",
        )
        out_html.filter.list = ["html"]
        out_polygons = arcpy.Parameter(
            displayName="Output Crown Severity Polygons", name="out_crown_polygons",
            datatype="DEFeatureClass", parameterType="Derived", direction="Output",
        )
        return [in_polygon, in_dem, spacing_m, freq, use_neighbor, freq_range, out_html, out_polygons]

    def isLicensed(self):
        return True

    def updateParameters(self, parameters):
        if parameters[4].value:
            parameters[5].enabled = True
        else:
            parameters[5].enabled = False

        if parameters[0].value and parameters[6].value is None:
            scratch = arcpy.env.scratchFolder or arcpy.env.scratchGDB
            base = "crown_distress_report_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".html"
            try:
                parameters[6].value = os.path.join(scratch, base)
            except Exception:
                pass
        return

    def execute(self, parameters, messages):
        in_polygon, in_dem = (parameter.valueAsText for parameter in parameters[:2])
        spacing_m = float(parameters[2].value)
        frequency = int(parameters[3].value)
        neighbor_mode = bool(parameters[4].value)
        neighbor_range = int(parameters[5].value or 0)
        out_html = parameters[6].valueAsText
        if not np.isfinite(spacing_m) or spacing_m <= 0 or frequency <= 0 or neighbor_range < 0:
            raise ValueError("Use positive transect spacing and sampling frequency, and a nonnegative neighbor range.")

        dem_path = arcpy.Describe(in_dem).catalogPath
        with rasterio.open(dem_path) as src:
            if src.crs is None or not src.crs.is_projected:
                raise ValueError("Use a DEM with a projected coordinate system.")
            elevations = src.read(1, masked=True).astype(float).filled(np.nan)
            elevations[(elevations == -32767) | ~np.isfinite(elevations)] = np.nan
            transform = src.transform
            crs = src.crs
        dem_sr = arcpy.SpatialReference()
        dem_sr.loadFromString(crs.to_wkt(version="WKT1_ESRI"))
        meters_per_unit = float(dem_sr.metersPerUnit)
        if not np.isfinite(meters_per_unit) or meters_per_unit <= 0:
            raise ValueError("The DEM coordinate system must have valid linear units.")

        poly_sr = arcpy.Describe(in_polygon).spatialReference
        if poly_sr.type == "Unknown":
            raise ValueError("Define the road polygon's coordinate system before running the tool.")
        transformations = arcpy.ListTransformations(poly_sr, dem_sr) if poly_sr != dem_sr else []
        polygons = []
        with arcpy.da.SearchCursor(in_polygon, ["SHAPE@"]) as cursor:
            for (geometry,) in cursor:
                if geometry is None or not geometry.pointCount:
                    continue
                if poly_sr != dem_sr:
                    geometry = (geometry.projectAs(dem_sr, transformations[0])
                                if transformations else geometry.projectAs(dem_sr))
                polygons.append(load_wkb(bytes(geometry.WKB)))
        polygon = unary_union(polygons)
        if polygon.is_empty or polygon.area <= 0:
            raise ValueError("Select a road polygon with a positive area.")
        angle = _road_angle(polygon)
        arcpy.AddMessage(f"Road axis {angle:.1f}° counterclockwise from grid east. Sampling perpendicular transects.")

        frequencies = (range(max(1, frequency - neighbor_range), frequency + neighbor_range + 1)
                       if neighbor_mode else [frequency])
        frequency_totals = {}
        for current in frequencies:
            arcpy.AddMessage(f"Analyzing {current} samples per 100 pixels.")
            result = _run_frequency(polygon, angle, transform, elevations, meters_per_unit, spacing_m,
                                    current, keep_profiles=current == frequency)
            frequency_totals[current] = result[0]
            if current == frequency:
                totals, counts, profiles, length_ft, segments = result

        html = _html_report(totals, counts, profiles, length_ft, frequency, spacing_m, angle,
                            frequency_totals if neighbor_mode else {})
        if os.path.dirname(out_html):
            os.makedirs(os.path.dirname(out_html), exist_ok=True)
        with open(out_html, "w", encoding="utf-8") as stream:
            stream.write(html)
        for severity, length in totals.items():
            arcpy.AddMessage(f"{severity} crown distress: {length:.2f} ft across {counts[severity]} transects.")
        arcpy.SetParameter(6, out_html)
        _write_severity_overlay(segments, dem_sr)
        arcpy.AddMessage(f"Report saved to {out_html}")
