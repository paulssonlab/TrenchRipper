# fmt: off
import h5py

import numpy as np
import pandas as pd
import skimage as sk
import scipy as sp
import scipy.ndimage
import scipy.signal
import scipy.optimize

from .daskutils import make_parquet_index
from .tracking import get_labeled_data


def get_trench_profile(seg_arr, img_arr, half_width_px=3, dilate_px=3):
    ## seg_arr and img_arr are one trench at one timepoint, flipped so that row 0 is the closed end
    cell_mask = seg_arr > 0
    if not cell_mask.any():
        return None

    ## widen the cell masks along the trench only, so a ring between two sister cells is still measured
    dilated_mask = sp.ndimage.binary_dilation(cell_mask, structure=np.ones((2 * dilate_px + 1, 1), bool))
    ## background is the median of pixels more than 4 px from any cell
    background_mask = ~sp.ndimage.binary_dilation(cell_mask, iterations=4)
    background = float(np.median(img_arr[background_mask])) if background_mask.any() else np.nan

    ## mean intensity of each row in a central band around the median column of the cells
    center_col = int(np.median(np.nonzero(cell_mask)[1]))
    band = slice(max(center_col - half_width_px, 0), center_col + half_width_px + 1)
    band_mask, band_img = dilated_mask[:, band], img_arr[:, band].astype(float)
    n_pixels = band_mask.sum(axis=1)
    profile = np.where(n_pixels > 0, (band_img * band_mask).sum(axis=1) / np.maximum(n_pixels, 1), np.nan)

    return profile, background, dilated_mask


def find_trench_rings(profile, background, pixel_microns, min_prominence, smooth_px=2.0, min_sep_um=0.5, max_fwhm_um=2.0):
    ## rows of the ring peaks on a trench profile; min_prominence is in intensity units
    profile = profile - background
    cell_rows = np.isfinite(profile)
    if (cell_rows.sum() < 5) or (np.median(profile[cell_rows]) <= 0):
        return []

    ring_rows = []
    ## each run of touching cells is smoothed and searched on its own, so smoothing never crosses a gap
    run_labels, n_runs = sp.ndimage.label(cell_rows)
    for run_idx in range(1, n_runs + 1):
        rows = np.flatnonzero(run_labels == run_idx)
        if len(rows) < 5:
            continue
        run_profile = sp.ndimage.gaussian_filter1d(profile[rows], smooth_px, mode="nearest")
        ## pad with the minimum so that peaks at the free ends of the run count
        run_profile = np.concatenate([[run_profile.min()], run_profile, [run_profile.min()]])
        peaks = sp.signal.find_peaks(run_profile, prominence=min_prominence, distance=max(1, min_sep_um / pixel_microns))[0]
        fwhm_um = sp.signal.peak_widths(run_profile, peaks, rel_height=0.5)[0] * pixel_microns
        ring_rows += [rows[0] + peak - 1 for peak in peaks[fwhm_um <= max_fwhm_um]]

    return ring_rows


def get_cell_extents(labeled_arr):
    ## labeled_arr is one timepoint of tracking.get_labeled_data, so that Segment Index is the one of the lineage table
    ## Segment Index, label, first and last row of each cell
    cell_extents = [{"Segment Index": segment_idx, "Label": rp.label, "First Row": rp.bbox[0], "Last Row": rp.bbox[2] - 1}
                    for segment_idx, rp in enumerate(sk.measure.regionprops(labeled_arr))]
    return pd.DataFrame(cell_extents, columns=["Segment Index", "Label", "First Row", "Last Row"])


def assign_rings_to_cells(ring_rows, cell_df, pixel_microns, tol_um=0.3):
    ## cell_df has one row per cell of this trench and timepoint: its extent and its "Global CellID" and "Mother CellID"
    ## rings with no tracked cell within tol_um are dropped
    tol = tol_um / pixel_microns
    cell_df = cell_df.reset_index(drop=True)
    get_position = lambda ring_row, first_row, last_row: (ring_row - first_row) / max(last_row - first_row, 1)

    rings = []
    for ring_row in ring_rows:
        nearby_cells = cell_df[(cell_df["First Row"] - tol <= ring_row) & (ring_row <= cell_df["Last Row"] + tol)
                               & cell_df["Global CellID"].notna()]
        if len(nearby_cells) == 0:
            continue
        cell, other_cell = nearby_cells.iloc[0], nearby_cells.iloc[-1]

        if (len(nearby_cells) == 2) and (cell["Mother CellID"] == other_cell["Mother CellID"]) and (cell["Mother CellID"] >= 0):
            ## a ring on the boundary between two sisters belongs to the pair: the owner is the mother
            position = get_position(ring_row, cell["First Row"], other_cell["Last Row"])
            ring = {"Ring Unit": "pair", "Owner CellID": int(cell["Mother CellID"]), "Ring Position": position,
                    "Ring Position in Mother": position, "Ring Segment Indices": [int(cell["Segment Index"]), int(other_cell["Segment Index"])]}
        else:
            ## otherwise the ring belongs to the cell that contains it
            containing_cells = nearby_cells[(nearby_cells["First Row"] <= ring_row) & (ring_row <= nearby_cells["Last Row"])]
            if len(containing_cells) > 0:
                cell = containing_cells.iloc[0]
            ## position over the cell and its sister together, if the sister is present
            sister = cell_df[(cell_df["Mother CellID"] == cell["Mother CellID"]) & (cell_df["Global CellID"] != cell["Global CellID"])
                             & (cell["Mother CellID"] >= 0)]
            position_in_mother = np.nan
            if len(sister) > 0:
                sister = sister.iloc[0]
                position_in_mother = get_position(ring_row, min(cell["First Row"], sister["First Row"]), max(cell["Last Row"], sister["Last Row"]))
            ring = {"Ring Unit": "cell", "Owner CellID": int(cell["Global CellID"]),
                    "Ring Position": get_position(ring_row, cell["First Row"], cell["Last Row"]), "Ring Position in Mother": position_in_mother,
                    "Ring Segment Indices": [int(cell["Segment Index"])]}
        rings.append({"Ring Row": ring_row, **ring})

    return rings


def get_ring_intensities(rings, cell_df, labeled_arr, img_arr, dilated_mask, background, pixel_microns, band_half_um=0.8):
    ## Ring Intensity: summed signal in a band around the ring, minus background and the diffuse signal of its cell(s)
    ## rings are in order of increasing row
    img_arr = img_arr.astype(float) - background
    n_rows = img_arr.shape[0]

    ## bands are +- band_half_um around each ring, cut at the midpoint between neighbouring rings
    ring_rows = np.array([ring["Ring Row"] for ring in rings], float)
    midpoints = (ring_rows[1:] + ring_rows[:-1]) / 2
    band_first_rows = np.maximum(ring_rows - band_half_um / pixel_microns, np.concatenate([[-np.inf], midpoints]))
    band_last_rows = np.minimum(ring_rows + band_half_um / pixel_microns, np.concatenate([midpoints, [np.inf]]))
    band_first_rows = np.clip(np.ceil(band_first_rows), 0, n_rows - 1).astype(int)
    band_last_rows = np.clip(np.floor(band_last_rows), 0, n_rows - 1).astype(int)
    in_band = np.zeros(n_rows, bool)
    for band_first_row, band_last_row in zip(band_first_rows, band_last_rows):
        in_band[band_first_row:band_last_row + 1] = True

    ## diffuse signal of each cell: median over its pixels outside every band
    diffuse = {}
    for segment_idx, label in zip(cell_df["Segment Index"], cell_df["Label"]):
        cell_mask = labeled_arr == label
        cell_mask[in_band] = False
        diffuse[segment_idx] = float(np.median(img_arr[cell_mask])) if cell_mask.any() else np.nan
    all_diffuse = np.array(list(diffuse.values()))

    for ring_idx, ring in enumerate(rings):
        ring_diffuse = np.array([diffuse[segment_idx] for segment_idx in ring["Ring Segment Indices"]])
        if np.isfinite(ring_diffuse).any():
            ring_diffuse = np.nanmean(ring_diffuse)
        ## if the band covers the whole cell, use the median over the other cells of this timepoint
        elif np.isfinite(all_diffuse).any():
            ring_diffuse = np.nanmedian(all_diffuse)
        else:
            ring_diffuse = np.nan
        band_first_row, band_last_row = band_first_rows[ring_idx], band_last_rows[ring_idx]
        band_mask = dilated_mask[band_first_row:band_last_row + 1]
        band_total = img_arr[band_first_row:band_last_row + 1][band_mask].sum()
        ring["Ring Intensity"] = float(band_total - ring_diffuse * band_mask.sum())
        ring["Diffuse Intensity"] = ring_diffuse
        ring["Band First Row"], ring["Band Last Row"] = int(band_first_row), int(band_last_row)

    return rings


def link_rings(ring_df, cell_df, max_position_change, max_position_change_in_mother, max_gap=1):
    ## ring_df has every ring of one trench, cell_df every cell of that trench; adds "Track" to ring_df
    ## a ring continues a track last seen up to max_gap + 1 timepoints earlier if its position changed by at most max_position_change
    ## (max_position_change_in_mother where the two are compared in the mother's coordinates: across a division or between sisters)
    cell_df = cell_df.dropna(subset=["Global CellID"]).drop_duplicates("Global CellID")
    mother_cellids = cell_df.set_index("Global CellID")["Mother CellID"].to_dict()
    in_mother_scale = max_position_change / max_position_change_in_mother
    ## leaving a ring unlinked costs just more than the worst allowed link, so a good link is never traded for two poor ones
    no_link_cost = max_position_change * 1.01

    def get_family(ring):
        mother_cellid = ring["Owner CellID"] if ring["Ring Unit"] == "pair" else mother_cellids.get(ring["Owner CellID"], -1)
        return mother_cellid if (mother_cellid is not None) and (mother_cellid >= 0) else None

    def get_position_change(ring, track_end):
        ## same cell or same pair, or the track's cell is now this pair
        if (ring["Owner CellID"] == track_end["Owner CellID"]) and ((ring["Ring Unit"] == track_end["Ring Unit"]) or (ring["Ring Unit"] == "pair")):
            return abs(ring["Ring Position"] - track_end["Ring Position"])
        ## the ring is in a daughter of the track's cell or pair
        if (ring["Ring Unit"] == "cell") and np.isfinite(ring["Ring Position in Mother"]) and (mother_cellids.get(ring["Owner CellID"], -2) == track_end["Owner CellID"]):
            return abs(ring["Ring Position in Mother"] - track_end["Ring Position"]) * in_mother_scale
        ## both are in the same mother: her pair or one of her daughters
        if (get_family(ring) is not None) and (get_family(ring) == get_family(track_end)) and np.isfinite(ring["Ring Position in Mother"])\
                and np.isfinite(track_end["Ring Position in Mother"]):
            return abs(ring["Ring Position in Mother"] - track_end["Ring Position in Mother"]) * in_mother_scale
        return None

    ring_df = ring_df.sort_values(["timepoints", "Ring Row"]).reset_index(drop=True)
    rings = ring_df.to_dict("index")
    tracks = {}
    track_ends = {}
    for timepoint, timepoint_df in ring_df.groupby("timepoints", sort=True):
        unlinked = list(timepoint_df.index)
        ## tracks seen at the previous timepoint are matched first, then tracks returning from a gap
        for lag in range(1, max_gap + 2):
            lag_tracks = [track for track, track_end in track_ends.items() if track_end["timepoints"] == timepoint - lag]
            if (len(lag_tracks) == 0) or (len(unlinked) == 0):
                continue
            cost = np.full((len(unlinked), len(lag_tracks)), no_link_cost)
            for i, ring_idx in enumerate(unlinked):
                for j, track in enumerate(lag_tracks):
                    position_change = get_position_change(rings[ring_idx], track_ends[track])
                    if (position_change is not None) and (position_change <= max_position_change):
                        cost[i, j] = position_change
            ## optimal one-to-one assignment
            for i, j in zip(*sp.optimize.linear_sum_assignment(cost)):
                if cost[i, j] < no_link_cost:
                    tracks[unlinked[i]] = lag_tracks[j]
            unlinked = [ring_idx for ring_idx in unlinked if ring_idx not in tracks]
        ## the rings left over start new tracks
        for ring_idx in timepoint_df.index:
            if ring_idx not in tracks:
                tracks[ring_idx] = len(track_ends)
            track_ends[tracks[ring_idx]] = rings[ring_idx]
    ring_df["Track"] = pd.Series(tracks, dtype=int)

    return ring_df


def get_ring_tracks(ring_df, min_peak_intensity, max_gap=1, min_timepoints=2):
    ## one row per track of one trench
    track_groups = ring_df.groupby("Track")
    first_timepoints, last_timepoints = track_groups["timepoints"].min(), track_groups["timepoints"].max()
    track_df = pd.DataFrame({"First Timepoint": first_timepoints})
    ## the first detection is too close to the start of the run to be the ring's assembly
    track_df["Censored Start"] = first_timepoints <= max_gap
    ## a persistent ring lasts min_timepoints or more and reaches min_peak_intensity
    track_df["Persistent"] = ((last_timepoints - first_timepoints + 1) >= min_timepoints) & (track_groups["Ring Intensity"].max() >= min_peak_intensity)

    return track_df


def get_division_rings(ring_df, cell_df, track_df, max_site_distance=0.1, look_back=2, merge_jump=1.6):
    ## one row per cell of one trench that divides into two tracked daughters: its division ring and its length when that ring was first seen
    cell_df = cell_df.dropna(subset=["Global CellID"])
    cellids = set(cell_df["Global CellID"])

    division_rings = []
    for mother_cellid, daughter_df in cell_df[cell_df["Mother CellID"] >= 0].groupby("Mother CellID"):
        if (daughter_df["Global CellID"].nunique() != 2) or (mother_cellid not in cellids):
            continue
        division_timepoint = int(daughter_df["timepoints"].min())
        daughter_df = daughter_df[daughter_df["timepoints"] == division_timepoint].sort_values("First Row")
        if len(daughter_df) != 2:
            continue
        mother_df = cell_df[cell_df["Global CellID"] == mother_cellid].sort_values("timepoints")
        division_ring = {"Global CellID": int(mother_cellid), "Division Timepoint": division_timepoint, "Division Ring Track": -1,
                         "Ring Assembly Timepoint": np.nan, "Ring Present at Birth": False, "Length at Ring Assembly": np.nan}
        ## the segmentation joined the mother to her neighbour in her last timepoint: no division ring is called
        division_ring["Merge Flag"] = bool(mother_df["Length"].iloc[-1] / mother_df["Length"].iloc[-2] > merge_jump) if len(mother_df) > 1 else False

        ## division site: the middle of the gap between the daughters, as a position along the two together
        first_daughter, second_daughter = daughter_df.iloc[0], daughter_df.iloc[1]
        division_site = ((first_daughter["Last Row"] + second_daughter["First Row"]) / 2 - first_daughter["First Row"])\
                        / max(second_daughter["Last Row"] - first_daughter["First Row"], 1)
        ## division ring: the last ring seen at the division site of the mother in the look_back timepoints before she divides
        site_rings = ring_df[(ring_df["timepoints"] >= division_timepoint - look_back) & (ring_df["timepoints"] < division_timepoint)
                             & (ring_df["Owner CellID"] == mother_cellid) & (ring_df["Ring Unit"] == "cell")]
        site_rings = site_rings[(site_rings["Ring Position"] - division_site).abs() <= max_site_distance]
        if len(site_rings) > 0:
            division_ring["Division Ring Track"] = int(site_rings.sort_values("timepoints").iloc[-1]["Track"])
            if not division_ring["Merge Flag"]:
                ## Length at Ring Assembly is the length at the first timepoint of that track, or the birth length if the ring was there at birth
                assembly_timepoint = int(track_df.loc[division_ring["Division Ring Track"], "First Timepoint"])
                division_ring["Ring Assembly Timepoint"] = assembly_timepoint
                division_ring["Ring Present at Birth"] = bool(assembly_timepoint < mother_df["timepoints"].iloc[0])
                assembly_df = mother_df[mother_df["timepoints"] == max(assembly_timepoint, mother_df["timepoints"].iloc[0])]
                if len(assembly_df) > 0:
                    division_ring["Length at Ring Assembly"] = assembly_df["Length"].iloc[0]
        division_rings.append(division_ring)

    columns = ["Global CellID", "Division Timepoint", "Division Ring Track", "Merge Flag", "Ring Assembly Timepoint", "Ring Present at Birth", "Length at Ring Assembly"]
    return pd.DataFrame(division_rings, columns=columns).set_index("Global CellID")


def get_file_rings(lineage_df, headpath, intensity_channel, pixel_microns, min_prominence, min_peak_intensity, max_position_change,
                   max_position_change_in_mother, seg_key="fluorsegmentation"):
    ## lineage_df has the lineage rows of one kymograph file; returns one row per ring detected in that file, with its track
    ring_dtypes = {"File Index": int, "File Trench Index": int, "timepoints": int, "Ring Row": int, "Ring Unit": str, "Owner CellID": int,
                   "Ring Position": float, "Ring Intensity": float, "Diffuse Intensity": float,
                   "Band First Row": int, "Band Last Row": int, "Track": int, "First Timepoint": int, "Censored Start": bool, "Persistent": bool}
    file_idx = int(lineage_df["File Index"].iloc[0])
    with h5py.File(headpath + "/kymograph/kymograph_" + str(file_idx) + ".hdf5", "r") as infile:
        intensity_data = infile[intensity_channel][:]
    with h5py.File(headpath + "/" + seg_key + "/segmentation_" + str(file_idx) + ".hdf5", "r") as infile:
        seg_data = infile["data"][:]
    lineage_df = lineage_df[["File Trench Index", "timepoints", "Segment Index", "Global CellID", "Mother CellID", "lane orientation"]]

    ring_output = []
    for file_trench_idx, trench_df in lineage_df.groupby("File Trench Index"):
        orientation = trench_df["lane orientation"].iloc[0]
        ## the cells as the lineage table numbers them: flipped, relabeled, without the cells that touch the trench opening
        labeled_data = get_labeled_data(seg_data[file_trench_idx], orientation)
        rings = []
        for timepoint, timepoint_df in trench_df.groupby("timepoints"):
            seg_arr, img_arr = seg_data[file_trench_idx, timepoint], intensity_data[file_trench_idx, timepoint]
            ## flip so that row 0 is the closed end of the trench
            if orientation == 1:
                seg_arr, img_arr = seg_arr[::-1], img_arr[::-1]
            trench_profile = get_trench_profile(seg_arr, img_arr)
            if trench_profile is None:
                continue
            profile, background, dilated_mask = trench_profile
            labeled_arr = labeled_data[timepoint]
            cell_df = get_cell_extents(labeled_arr).merge(timepoint_df, on="Segment Index", how="left")
            timepoint_rings = find_trench_rings(profile, background, pixel_microns, min_prominence)
            timepoint_rings = assign_rings_to_cells(timepoint_rings, cell_df, pixel_microns)
            timepoint_rings = get_ring_intensities(timepoint_rings, cell_df, labeled_arr, img_arr, dilated_mask, background, pixel_microns)
            rings += [{"timepoints": timepoint, **ring} for ring in timepoint_rings]
        if len(rings) == 0:
            continue
        ring_df = link_rings(pd.DataFrame(rings), trench_df, max_position_change, max_position_change_in_mother)
        ring_df = ring_df.join(get_ring_tracks(ring_df, min_peak_intensity), on="Track")
        ring_df["File Trench Index"] = file_trench_idx
        ring_output.append(ring_df)

    ## a file without any ring gives an empty table with the same columns
    ring_output = pd.concat(ring_output) if len(ring_output) > 0 else pd.DataFrame(columns=list(ring_dtypes))
    ring_output["File Index"] = file_idx
    ring_output = ring_output[list(ring_dtypes)].astype(ring_dtypes)
    index_columns = ["File Index", "File Trench Index", "timepoints", "Ring Row"]
    ring_output["Ring Parquet Index"] = make_parquet_index(ring_output, index_columns, np.array([4, 4, 3, 0]))

    return ring_output.set_index("Ring Parquet Index").sort_index()


def get_file_cell_rings(lineage_df, ring_df, pixel_microns):
    ## lineage_df and ring_df have the lineage rows and the rings of one kymograph file
    ## returns, for each lineage row, the rings of the cell at that timepoint and the division ring values of the cell
    cell_df = lineage_df[["File Trench Index", "timepoints", "Global CellID", "Mother CellID", "Length"]].copy()
    ## first and last row of each cell from its bounding box, increasing from the closed end of the trench
    first_row, last_row = (lineage_df["bbox_min_row"] / pixel_microns).round(), (lineage_df["bbox_max_row"] / pixel_microns).round() - 1
    flipped = lineage_df["lane orientation"] == 1
    cell_df["First Row"], cell_df["Last Row"] = first_row.where(~flipped, -last_row), last_row.where(~flipped, -first_row)

    ## rings of each cell at each timepoint; a ring on a sister pair belongs to neither sister
    cell_ring_groups = ring_df[ring_df["Ring Unit"] == "cell"].groupby(["Owner CellID", "timepoints"])["Ring Intensity"]
    cell_ring_df = pd.DataFrame({"Number of Rings": cell_ring_groups.size(), "Total Ring Intensity": cell_ring_groups.sum()})
    cell_ring_df = cell_df[["Global CellID", "timepoints"]].join(cell_ring_df, on=["Global CellID", "timepoints"]).fillna(0)

    ## division ring of each cell, trench by trench: track numbers start again in every trench
    division_df = []
    for file_trench_idx, trench_cell_df in cell_df.groupby("File Trench Index"):
        trench_ring_df = ring_df[ring_df["File Trench Index"] == file_trench_idx]
        track_df = trench_ring_df.drop_duplicates("Track").set_index("Track")
        division_df.append(get_division_rings(trench_ring_df, trench_cell_df, track_df))
    division_df = pd.concat(division_df).drop(columns=["Division Timepoint"])
    cell_ring_df = cell_ring_df.join(division_df, on="Global CellID").drop(columns=["Global CellID", "timepoints"])
    ## cells that do not divide have no division ring
    cell_ring_df = cell_ring_df.fillna({"Division Ring Track": -1, "Merge Flag": False, "Ring Present at Birth": False})
    cell_ring_dtypes = {"Number of Rings": int, "Total Ring Intensity": float, "Division Ring Track": int, "Merge Flag": bool,
                        "Ring Assembly Timepoint": float, "Ring Present at Birth": bool, "Length at Ring Assembly": float}

    return cell_ring_df.astype(cell_ring_dtypes)
