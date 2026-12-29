suppressPackageStartupMessages(library(mgcv))

year <- as.integer(Sys.getenv("ET_YEAR", "2018"))
input_root <- Sys.getenv("ET_PIXEL_ROOT", file.path("input_data", year, "city_pixels"))
output_root <- Sys.getenv("ET_OUTPUT_ROOT", file.path("reproduced", year))
resume <- identical(Sys.getenv("ET_RESUME", "0"), "1")
min_n <- 1000L
n_points <- 200L
nthreads <- 2L

if (is.na(year) || !dir.exists(input_root)) stop("Invalid year or pixel input directory: ", input_root)
city_dirs <- sort(list.dirs(input_root, recursive = FALSE, full.names = TRUE))
city_dirs <- city_dirs[startsWith(basename(city_dirs), "fua_code=")]
if (!length(city_dirs)) stop("No FUA pixel partitions found.")
if (dir.exists(output_root) && length(list.files(output_root, all.files = TRUE, no.. = TRUE)) && !resume)
  stop("Output directory is not empty. Use a new directory or explicitly resume the same run.")

checkpoint_dir <- file.path(output_root, ".gam_checkpoints")
dir.create(checkpoint_dir, recursive = TRUE, showWarnings = FALSE)

fit_city <- function(city_dir, code) {
  n <- NA_integer_
  tryCatch({
    ds <- arrow::open_dataset(city_dir, format = "parquet")
    df <- as.data.frame(dplyr::collect(dplyr::select(ds, ET, LST, IMD, DEM)))
    df[] <- lapply(df, as.numeric)
    n <- nrow(df)
    if (n < min_n) stop("Insufficient model-ready pixels.")
    if (!all(vapply(df, function(x) all(is.finite(x)), logical(1))))
      stop("Non-finite model input.")

    q <- as.numeric(quantile(df$ET, c(0.01, 0.99)))
    if (q[2] <= q[1]) stop("Invalid ET prediction range.")
    grid <- data.frame(ET = seq(q[1], q[2], length.out = n_points),
                       IMD = median(df$IMD), DEM = median(df$DEM))

    model <- bam(LST ~ s(ET, k = 20) + s(IMD, k = 10) + s(DEM, k = 20),
                 data = df, method = "fREML", discrete = TRUE,
                 nthreads = nthreads, gc.level = 1)
    sm <- summary(model)
    pred <- predict(model, newdata = grid, type = "response", se.fit = TRUE)
    if (!all(is.finite(pred$fit)) || !all(is.finite(pred$se.fit)))
      stop("Non-finite GAM prediction.")

    curves <- data.frame(fua_code = code, ET = grid$ET,
                         fit = as.numeric(pred$fit), se = as.numeric(pred$se.fit),
                         IMD = grid$IMD, DEM = grid$DEM)
    quality <- data.frame(fua_code = code, status = "success", error = NA_character_,
                          n_fit = n, r_sq = sm$r.sq, dev_expl = sm$dev.expl,
                          RMSE = sqrt(mean(residuals(model, type = "response")^2)))
    list(curves = curves, quality = quality)
  }, error = function(e) {
    list(curves = NULL,
         quality = data.frame(fua_code = code, status = "failed", error = conditionMessage(e),
                              n_fit = n, r_sq = NA_real_, dev_expl = NA_real_, RMSE = NA_real_))
  })
}

results <- lapply(seq_along(city_dirs), function(i) {
  code <- sub("^fua_code=", "", basename(city_dirs[i]))
  path <- file.path(checkpoint_dir, paste0(code, ".rds"))
  cat(i, "/", length(city_dirs), code, "\n")
  if (resume && file.exists(path)) {
    old <- readRDS(path)
    if (identical(old$quality$status, "success")) return(old)
  }
  result <- fit_city(city_dirs[i], code)
  saveRDS(result, path)
  gc(verbose = FALSE)
  result
})

quality <- do.call(rbind, lapply(results, function(x) x$quality))
readr::write_csv(quality, file.path(output_root, "GAM_model_quality.csv"))
curves <- do.call(rbind, lapply(results, function(x) x$curves))
if (is.null(curves)) stop("No successful models; see GAM_model_quality.csv.")
readr::write_csv(curves, file.path(output_root, "GAM_curves.csv"))
cat("Successful models:", sum(quality$status == "success"), "/", nrow(quality), "\n")
