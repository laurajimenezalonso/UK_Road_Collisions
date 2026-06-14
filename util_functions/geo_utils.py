import geopandas as gpd
from matplotlib.lines import Line2D
import pandas as pd
import numpy as np
from shapely.geometry import Point, Polygon
import matplotlib.pyplot as plt


# ---------------------------------------------------------
# CLEAN COORDINATES (OSGR → WGS84)
# ---------------------------------------------------------

def add_clean_coordinates(df):
    """
    Add new_longitude and new_latitude to the collisions dataframe
    using OSGR easting/northing as the source of truth.
    """

    # Create geometry in British National Grid (OSGR)
    gdf_osgr = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(
            df['location_easting_osgr'],
            df['location_northing_osgr']
        ),
        crs='EPSG:27700'
    )

    # Convert to WGS84 (lat/lon)
    gdf_wgs84 = gdf_osgr.to_crs('EPSG:4326')

    # Add new coordinate columns
    df['new_longitude'] = gdf_wgs84.geometry.x
    df['new_latitude'] = gdf_wgs84.geometry.y

    return df

# ---------------------------------------------------------
# LAD CHOROPLETH FUNCTIONS
# ---------------------------------------------------------

def load_lad_boundaries(path_to_shapefile: str) -> gpd.GeoDataFrame:
    '''
    Load Local Authority District (LAD) boundaries from ONS shapefile.
    '''
    lad = gpd.read_file(path_to_shapefile)
    lad = lad.to_crs('EPSG:4326')  # ensure lat/lon
    return lad



# Convert collisions to GeoDataFrame
def collisions_to_gdf(df: pd.DataFrame) -> gpd.GeoDataFrame:
    '''
    Convert collisions dataframe to GeoDataFrame using longitude/latitude.
    '''
    gdf = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df.new_longitude, df.new_latitude),
        crs='EPSG:4326'
    )
    return gdf

# Spatial join
def assign_collisions_to_lad(gdf_collisions: gpd.GeoDataFrame,
                             gdf_lad: gpd.GeoDataFrame,
                             predicate: str = "intersects") -> gpd.GeoDataFrame:
    '''
    Spatial join: assign each collision to a Local Authority District.
    '''
    joined = gpd.sjoin(
        gdf_collisions,
        gdf_lad,
        how='left',
        predicate=predicate
    )
    return joined



# Count collisions per LAD
def count_collisions_by_lad(joined: gpd.GeoDataFrame) -> pd.DataFrame:
    '''
    Count collisions per Local Authority District (LAD).
    '''
    counts = joined.groupby('LAD23NM').size().reset_index(name='n_collisions')
    return counts

# Merge back into LAD map
def merge_counts_into_lad_map(lad: gpd.GeoDataFrame, counts: pd.DataFrame) -> gpd.GeoDataFrame:
    '''
    Merge collision counts into LAD map.
    '''
    lad_counts = lad.merge(counts, on='LAD23NM', how='left').fillna(0)
    return lad_counts

def plot_lad_choropleth(gdf_lad: gpd.GeoDataFrame,
                        counts: pd.DataFrame,
                        lad_name_col: str = 'LAD23NM',
                        cmap: str = 'Reds',
                        figsize=(10, 12),
                        title: str = 'Collisions per Local Authority District',
                        save_path: str = None):
    '''
    Plot a choropleth map of collisions per LAD.
    '''
    # merge counts into LAD boundaries
    lad_counts = gdf_lad.merge(counts, on=lad_name_col, how='left')
    lad_counts['n_collisions'] = lad_counts['n_collisions'].fillna(0)

    # plot
    fig, ax = plt.subplots(figsize=figsize)
    lad_counts.plot(
        column='n_collisions',
        cmap=cmap,
        legend=True,
        edgecolor='black',
        linewidth=0.3,
        ax=ax
    )
    ax.set_title(title, fontsize=14)
    ax.set_axis_off()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()
    plt.show()


def aggregate_london_by_zone(lad_gdf, zone_dict):
    lad = lad_gdf.copy()
    lad["LONDON_ZONE"] = None

    for zone, boroughs in zone_dict.items():
        lad.loc[
            lad["LAD23NM"].isin(boroughs),
            "LONDON_ZONE"
        ] = zone

    # separar Londres del resto
    lad_london = lad[lad["LONDON_ZONE"].notnull()]
    lad_rest   = lad[lad["LONDON_ZONE"].isnull()]

    # disolver Londres por macro‑zona
    london_agg = lad_london.dissolve(
        by="LONDON_ZONE",
        as_index=False
    )

    # renombrar columna para unificar con LAD
    london_agg["LAD23NM"] = london_agg["LONDON_ZONE"]

    # unir todo
    lad_final = pd.concat(
        [lad_rest, london_agg],
        ignore_index=True
    )

    return lad_final



def plot_uk_fatal_clusters_lad(
    collisions,
    lad_gdf,
    save_path=None,
    lon_col=None,
    lat_col=None,
    severity_col='collision_severity',
    fatal_value=1,
    figsize=(8.5, 10),
    gridsize=120,
    cmap="Blues",
    point_alpha=0.85,
    density_alpha=1.0,
    zoom_uk=True,
    title='UK collisions: density (non-fatal) + fatal points (LAD outline)'
):
    """
    Plot UK outline from a provided LAD GeoDataFrame, plus:
      - non-fatal collisions as hexbin density (log scale)
      - fatal collisions as points on top

    Parameters
    ----------
    collisions : pd.DataFrame
        Must contain lon/lat columns (either new_longitude/new_latitude or longitude/latitude).
    lad_gdf : gpd.GeoDataFrame
        LAD boundaries already loaded (any CRS). We'll convert to EPSG:4326.
    save_path : Path or str, optional
        If given, saves the figure.
    lon_col, lat_col : str, optional
        If None, will auto-pick new_longitude/new_latitude else longitude/latitude.
    """

    import numpy as np
    import geopandas as gpd
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    # --- pick coordinate columns automatically ---
    if lon_col is None:
        lon_col = 'new_longitude' if 'new_longitude' in collisions.columns else 'longitude'
    if lat_col is None:
        lat_col = 'new_latitude' if 'new_latitude' in collisions.columns else 'latitude'

    # --- ensure LAD is in lat/lon ---
    lad = lad_gdf.to_crs('EPSG:4326').copy()

    # dissolve all LADs to a single UK outline
    uk_outline = lad.dissolve()

    # --- build GeoDataFrame of collisions ---
    gdf = gpd.GeoDataFrame(
        collisions,
        geometry=gpd.points_from_xy(collisions[lon_col], collisions[lat_col]),
        crs='EPSG:4326'
    )

    # drop invalid geometries (NaN or empty)
    gdf = gdf[gdf.geometry.notnull() & ~gdf.geometry.is_empty].copy()

    fatal = gdf[gdf[severity_col] == fatal_value]
    nonfatal = gdf[gdf[severity_col] != fatal_value]

    fig, ax = plt.subplots(figsize=figsize)

    # --- UK outline ---
    uk_outline.boundary.plot(ax=ax, color='black', linewidth=0.7)

    # --- nonfatal density via hexbin (log scale) ---
    x = nonfatal.geometry.x.to_numpy()
    y = nonfatal.geometry.y.to_numpy()

    hb = ax.hexbin(
        x, y,
        gridsize=gridsize,
        mincnt=1,
        cmap=cmap,
        norm=LogNorm(),
        alpha=density_alpha
    )

    cbar = fig.colorbar(hb, ax=ax, shrink=0.72)
    cbar.set_label("Non-fatal density (log scale)")

    # --- fatal points on top ---
    if len(fatal) > 0:
        fatal.plot(
            ax=ax,
            markersize=10,
            color='crimson',
            alpha=point_alpha,
            linewidth=0,
            rasterized=True
        )
   
    legend_elements = [
    Line2D([0], [0], marker='o', color='crimson', label='Fatal', markersize=8, linestyle=''),
    Line2D([0], [0], marker='s', color='blue', label='Non-fatal (density)', markersize=10, linestyle='')
    ]

    ax.legend(handles=legend_elements, loc='lower right', fontsize=9)

    ax.set_title(title, fontsize=14)
    ax.set_axis_off()

    # --- optional zoom to UK extent ---
    if zoom_uk:
        ax.set_xlim(-8.5, 2.5)
        ax.set_ylim(49.5, 60.9)
    else:
        # set a wider extent to show all points (including outliers)
        margin = 0.1
        ax.set_xlim(gdf.geometry.x.min() - margin, gdf.geometry.x.max() + margin)
        ax.set_ylim(gdf.geometry.y.min() - margin, gdf.geometry.y.max() + margin)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()
    plt.close()




def load_roads(base_path: str):
    import geopandas as gpd
    import pandas as pd
    import glob
    import os

    '''
    Load road network from shapefile.
    '''

    shapefiles = glob.glob(os.path.join(base_path, "**/*_RoadLink.shp"), recursive=True)
    gdfs = [gpd.read_file(shp) for shp in shapefiles]
    roads = gpd.GeoDataFrame(pd.concat(gdfs, ignore_index=True))

    return roads.to_crs("EPSG:4326")
