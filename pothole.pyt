"""ArcGIS Pro toolbox for measuring a delineated pothole from a DEM."""

from pathlib import Path

import arcpy
import numpy as np
import plotly.graph_objects as go
import rasterio
from rasterio.errors import WindowError
from rasterio.features import geometry_window
from shapely.geometry import MultiPoint, Point, mapping
from shapely.prepared import prep
from shapely.wkb import loads as load_wkb

try:
    from shapely import intersects_xy
except ImportError:
    intersects_xy = None

METERS_PER_INCH = 0.0254
METERS_PER_FOOT = 0.3048
SEVERITY_MATRIX = (
    ("Low", "Low", "Medium", "Medium"),
    ("Low", "Medium", "Medium", "High"),
    ("Medium", "High", "High", "High"),
)
COLORS = {"Low": "#2e7d32", "Medium": "#e65100", "High": "#c62828", "None": "#526071"}


def severity_cell(depth_inches, width_feet):
    # Remove conversion noise at exact cutoffs before looking up the class.
    depth = round(depth_inches, 10)
    width = round(width_feet, 10)
    if depth < 0.5:
        return None
    return int(np.searchsorted([2, 4], depth, side="right")), int(
        np.searchsorted([1, 2, 3], width, side="right")
    )


def analyze_pothole(elevations, transform, meters_per_unit):
    """Measure elevation range and maximum distance between valid cell centers."""
    valid = np.isfinite(elevations)
    if valid.sum() < 3:
        raise ValueError("The pothole polygon must contain at least three valid DEM cell centers.")

    # Only each row's two extremes can contribute to the convex hull.
    rows = np.flatnonzero(valid.any(axis=1))
    left = np.argmax(valid[rows], axis=1)
    right = valid.shape[1] - 1 - np.argmax(valid[rows, ::-1], axis=1)
    cols = np.r_[left, right] + 0.5
    row_centers = np.tile(rows, 2) + 0.5
    xs = (transform.a * cols + transform.b * row_centers) * meters_per_unit
    ys = (transform.d * cols + transform.e * row_centers) * meters_per_unit
    hull = MultiPoint(np.column_stack((xs, ys))).convex_hull
    vertices = np.asarray(hull.exterior.coords[:-1] if hull.geom_type == "Polygon" else hull.coords)
    width_squared = 0.0
    for i, point in enumerate(vertices[:-1]):
        delta = vertices[i + 1:] - point
        width_squared = max(width_squared, float(np.max(np.sum(delta * delta, axis=1))))

    width_m = float(np.sqrt(width_squared))
    minimum, maximum = float(elevations[valid].min()), float(elevations[valid].max())
    depth_m = maximum - minimum
    depth_in = depth_m / METERS_PER_INCH
    width_ft = width_m / METERS_PER_FOOT
    cell = severity_cell(depth_in, width_ft)
    return {
        "depth_m": depth_m,
        "depth_in": depth_in,
        "width_m": width_m,
        "width_ft": width_ft,
        "min_elevation": minimum,
        "max_elevation": maximum,
        "pixel_width": float(np.hypot(transform.a, transform.d)) * meters_per_unit,
        "pixel_height": float(np.hypot(transform.b, transform.e)) * meters_per_unit,
        "cell": cell,
        "severity": SEVERITY_MATRIX[cell[0]][cell[1]] if cell is not None else "None",
    }


def read_pothole_elevations(dem, polygon):
    """Read a cropped DEM window and retain cells whose centers meet the polygon."""
    try:
        window = geometry_window(dem, [mapping(polygon)])
    except WindowError as error:
        raise ValueError("The pothole polygon does not overlap the DEM.") from error
    transform = dem.window_transform(window)
    elevations = dem.read(1, window=window, masked=True).astype(float).filled(np.nan)
    cols = np.arange(elevations.shape[1]) + 0.5
    rows = np.arange(elevations.shape[0])[:, None] + 0.5
    x = transform.a * cols + transform.b * rows + transform.c
    y = transform.d * cols + transform.e * rows + transform.f
    if intersects_xy is not None:
        inside = intersects_xy(polygon, x, y)
    else:
        prepared = prep(polygon)
        inside = np.fromiter((prepared.intersects(Point(east, north))
                              for east, north in zip(x.flat, y.flat)), dtype=bool,
                             count=elevations.size).reshape(elevations.shape)
    elevations[~inside | (elevations == -32767) | ~np.isfinite(elevations)] = np.nan
    return elevations, transform


def generate_pothole_html(elevations, transform, meters_per_unit, result):
    """Create a self-contained 3D report in the DEM's grid orientation."""
    rows, cols = np.indices(elevations.shape, dtype=float)
    rows += 0.5
    cols += 0.5
    # Use the projected axes of the affine transform, including rotation.
    east = (transform.a * cols + transform.b * rows) * meters_per_unit
    north = (transform.d * cols + transform.e * rows) * meters_per_unit
    fig = go.Figure(go.Surface(
        x=east - east.min(), y=north - north.min(), z=elevations,
        colorscale="Viridis", colorbar=dict(title="Elevation (m)"),
        hovertemplate="East %{x:.2f} m<br>North %{y:.2f} m<br>Elevation %{z:.3f} m<extra></extra>",
    ))
    fig.update_layout(height=510, margin=dict(l=0, r=0, t=8, b=0), scene=dict(
        xaxis_title="Grid east offset (m)", yaxis_title="Grid north offset (m)",
        zaxis_title="Elevation (m)", zaxis=dict(showspikes=False),
    ))
    plot = fig.to_html(full_html=False, include_plotlyjs=True, config={"responsive": True})

    matrix_rows = []
    depth_labels = ("0.5 to <2 in", "2 to <4 in", "≥4 in")
    for i, depth_label in enumerate(depth_labels):
        cells = []
        for j, severity in enumerate(SEVERITY_MATRIX[i]):
            match = result["cell"] == (i, j)
            marker = ' class="active" aria-current="true"' if match else ""
            cells.append(f'<td{marker} style="color:{COLORS[severity]}">{severity}</td>')
        matrix_rows.append(f'<tr><th scope="row">{depth_label.replace("<", "&lt;")}</th>{"".join(cells)}</tr>')

    severity = result["severity"]
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pothole Analysis Report</title>
<style>
    body {{ margin: 24px; font: 15px Arial, sans-serif; color: #182330; background: #f3f6f8 }}
    main {{ max-width: 1120px; margin: auto }}
    h1 {{ margin-bottom: 6px }}
    h2 {{ margin-top: 0; font-size: 18px }}
    .meta {{ color: #526071 }}
    .summary {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; align-items: start }}
    section {{ min-width: 0; padding: 16px; background: white; border: 1px solid #d6dfe6;
               border-radius: 8px; margin-bottom: 16px; overflow-x: auto }}
    table {{ width: 100%; border-collapse: collapse }}
    th, td {{ padding: 8px; text-align: left; border-bottom: 1px solid #dde4ea }}
    .active {{ background: #edf2f6; outline: 2px solid currentColor; outline-offset: -2px; font-weight: bold }}
    @media (max-width: 760px) {{ .summary {{ grid-template-columns: 1fr; gap: 0 }} }}
</style>
</head>
<body>
<main>
<h1>Pothole Analysis Report</h1>
<p class="meta">Severity <strong style="color:{COLORS[severity]}">{severity}</strong> ·
    DEM elevations assumed to be in meters</p>
<div class="summary">
<section><h2>Measurements</h2><table>
    <tr><th scope="row">Depth (max − min)</th><td>{result['depth_in']:.2f} in ({result['depth_m']:.4f} m)</td></tr>
    <tr><th scope="row">Width (maximum diameter)</th><td>{result['width_ft']:.2f} ft
        ({result['width_m'] / METERS_PER_INCH:.2f} in, {result['width_m']:.4f} m)</td></tr>
    <tr><th scope="row">Minimum elevation</th><td>{result['min_elevation']:.4f} m</td></tr>
    <tr><th scope="row">Maximum elevation</th><td>{result['max_elevation']:.4f} m</td></tr>
    <tr><th scope="row">DEM cell size</th><td>{result['pixel_width']:.4f} × {result['pixel_height']:.4f} m</td></tr>
</table></section>
<section><h2>Severity Classification</h2><table>
    <thead><tr><th scope="col">Depth / width</th><th scope="col">&lt;1 ft</th>
       <th scope="col">1 to &lt;2 ft</th><th scope="col">2 to &lt;3 ft</th><th scope="col">≥3 ft</th></tr></thead>
    <tbody>{"".join(matrix_rows)}</tbody>
</table><p class="meta">Depths under 0.5 in receive no severity class.</p></section>
</div>
<section><h2>3D Elevation Surface</h2>{plot}</section>
</main>
</body>
</html>"""


class Toolbox:
    def __init__(self):
        self.label = "Pothole Analysis"
        self.alias = "pothole"
        self.tools = [PotholeAnalysis]


class PotholeAnalysis:
    def __init__(self):
        self.label = "Measure Pothole"
        self.description = "Measure depth and width inside one pothole polygon and generate a 3D HTML report."

    def getParameterInfo(self):
        polygon = arcpy.Parameter(
            displayName="Pothole Polygon", name="in_polygon", datatype="GPFeatureLayer",
            parameterType="Required", direction="Input",
        )
        polygon.filter.list = ["Polygon"]
        dem = arcpy.Parameter(
            displayName="Elevation DEM", name="in_dem", datatype="DERasterDataset",
            parameterType="Required", direction="Input",
        )
        report = arcpy.Parameter(
            displayName="Output HTML Report", name="out_html", datatype="DEFile",
            parameterType="Required", direction="Output",
        )
        report.filter.list = ["html"]
        return [polygon, dem, report]

    def isLicensed(self):
        return True

    def execute(self, parameters, messages):
        in_polygon, in_dem, out_html = (p.valueAsText for p in parameters)
        poly_sr = arcpy.Describe(in_polygon).spatialReference
        if poly_sr.type == "Unknown":
            raise ValueError("Define the pothole polygon's coordinate system before running the tool.")
        with arcpy.da.SearchCursor(in_polygon, ["SHAPE@"]) as cursor:
            polygon_row = next(cursor, None)
            if polygon_row is None or next(cursor, None) is not None:
                raise ValueError("Select exactly one pothole polygon.")
        geometry = polygon_row[0]
        if geometry is None or not geometry.pointCount:
            raise ValueError("Select a pothole polygon with a valid geometry.")

        with rasterio.open(arcpy.Describe(in_dem).catalogPath) as dem:
            if dem.crs is None or not dem.crs.is_projected:
                raise ValueError("Use a DEM with a projected coordinate system.")
            dem_sr = arcpy.SpatialReference()
            dem_sr.loadFromString(dem.crs.to_wkt(version="WKT1_ESRI"))
            meters_per_unit = float(dem_sr.metersPerUnit)
            if not np.isfinite(meters_per_unit) or meters_per_unit <= 0:
                raise ValueError("The DEM coordinate system must have valid linear units.")
            if poly_sr != dem_sr:
                transformations = arcpy.ListTransformations(poly_sr, dem_sr)
                geometry = (geometry.projectAs(dem_sr, transformations[0])
                            if transformations else geometry.projectAs(dem_sr))
            polygon = load_wkb(bytes(geometry.WKB))
            if polygon.is_empty or polygon.area <= 0 or not polygon.is_valid:
                raise ValueError("Select a valid pothole polygon with a positive area.")
            elevations, transform = read_pothole_elevations(dem, polygon)

        result = analyze_pothole(elevations, transform, meters_per_unit)
        report = Path(out_html)
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(generate_pothole_html(elevations, transform, meters_per_unit, result), encoding="utf-8")
        arcpy.SetParameterAsText("out_html", str(report))
        arcpy.AddMessage(f"Depth {result['depth_in']:.2f} in, width {result['width_ft']:.2f} ft, "
                         f"severity {result['severity']}.")
        arcpy.AddMessage(f"Report saved to {report}")
