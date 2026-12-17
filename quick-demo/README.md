# Quick Demo — Model Any Glacier from its RGI ID

The simplest way to get started with IGM: model any glacier worldwide from its [Randolph Glacier Inventory](https://www.glims.org/RGI/) (RGI) ID, with the data and climate of [OGGM](https://oggm.org/) and the pretrained ice-flow emulator. This example models the Great Aletsch Glacier (Switzerland) from 2000 to 2100, with a warming of 4 °C from 2020 to 2100. The [Your own glacier](https://igm-model.org/latest/tutorials/own_glacier/) page of the documentation explains it step by step.

**Tip:** Prefix any command with `TF_CPP_MIN_LOG_LEVEL=3` to suppress verbose TensorFlow messages.

## Usage

```bash
igm_run +experiment=params
```

To model another glacier, give its RGI 7.0 ID and delete `data/input.nc` (it is written only if it does not exist):
```bash
rm data/input.nc
igm_run +experiment=params inputs.oggm_shop.RGI_ID="RGI2000-v7.0-G-11-01450"
```

Results are saved in a timestamped subfolder under `outputs/`: `output.nc` holds the saved fields every 5 years, and `output_ts.nc` the ice volume and area. View them with `igm_viz`, `ncview` or any NetCDF tool. `clean.sh` removes `outputs/` and `data/`.

The simulation is defined in `experiment/params.yaml`:

### Data download (`oggm_shop` input)

On the first run, `oggm_shop` downloads the glacier directory of OGGM into `data/` and writes `data/input.nc`; later runs reuse both. It holds:
- the surface elevation (Copernicus DEM GLO-90),
- the estimated ice thickness and the observed surface velocities,
- the glacier outline and mask (RGI 7.0),
- the monthly climate (GSWP3-W5E5, 1901–2019) and the calibrated SMB parameters.

The grid spacing is chosen by OGGM from the size of the glacier (up to 200 m).

### Climate and surface mass balance (`climate` and `smb`, `method: oggm`)

The monthly temperature and precipitation come from the OGGM climate data until 2019. After that, each year is drawn at random in `ref_period` (1990–2019), warmed by the temperature offset of `clim_trend_array` (0 °C in 2020, 4 °C in 2100). The SMB is the monthly temperature-index model of OGGM, calibrated on geodetic mass balances.

### Ice flow (`iceflow`)

`common: iceflow_offline` loads the pretrained emulator `dahunet_mini`, used without training. The friction `tau_ref` and the Arrhenius factor keep their defaults (0.215 MPa and 78 MPa⁻³ yr⁻¹); compare `velsurf_mag` with the observed `velsurfobs_mag` to adjust them.

### Outputs (`local` + `live_dashboard`)

`local` saves `topg`, `usurf`, `thk`, `smb`, `velsurf_mag` and `velsurfobs_mag` every 5 years; `live_dashboard` shows the ice thickness and speed during the run.
