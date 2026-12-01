import { defineConfig, mergeConfig } from "vite";
import baseConfig from "./vite.config.js";

// `public/` is the deployment output, not an input. Disable Vite's default
// publicDir copying so old build files don't get copied back into dist.
export default mergeConfig(
  baseConfig,
  defineConfig({
    publicDir: false,
  })
);
