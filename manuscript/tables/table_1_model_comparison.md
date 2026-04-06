# Table 1. Model comparison

| model | window | transform | rank | delay | mean_r2 | median_r2 | note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Exact DMD | 2015-2024 | log1p | 12 |  | -0.087 | -0.075 | Full-window statewide benchmark |
| Hankel DMD | 2015-2024 | log1p | 12 | 26 | 0.186 | 0.158 | Full-window statewide benchmark |
| Seasonal climatology | 2015-2024 |  |  |  | 0.241 | 0.207 | Full-window baseline |
| Seasonal naive (lag 52) | 2015-2024 |  |  | 52 | -0.145 | -0.001 | Full-window baseline |
| Hankel DMD | 2020-2024 | log1p | 16 | 52 | 0.813 | 0.814 | Best sensitivity-grid configuration |
| Seasonal climatology | 2020-2024 |  |  |  | 0.328 | 0.306 | Matched-window baseline for best Hankel run |
