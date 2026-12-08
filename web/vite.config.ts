import { defineConfig } from "vite";

export default defineConfig({
  worker: { format: "es" },
  server: { fs: { allow: [".."] } },
});
