import { resolve } from "node:path";
import { defineConfig } from "vite";

export default defineConfig({
  base: "/",
  build: {
    outDir: "dist",
    emptyOutDir: true,
    rollupOptions: {
      input: {
        landing: resolve(__dirname, "index.html"),
        planner: resolve(__dirname, "planner.html"),
        estimator: resolve(__dirname, "estimator.html"),
        trends: resolve(__dirname, "trends.html"),
        benchmarks: resolve(__dirname, "benchmarks.html"),
        methodology: resolve(__dirname, "methodology.html"),
      },
    },
  },
  server: {
    port: 5173,
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8000",
        changeOrigin: true,
      },
    },
  },
});
