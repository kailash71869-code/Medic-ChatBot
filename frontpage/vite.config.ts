import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/get": "http://127.0.0.1:8080",
      "/history": "http://127.0.0.1:8080",
      "/health": "http://127.0.0.1:8080",
      "/auth": "http://127.0.0.1:8080",
      "/admin": "http://127.0.0.1:8080",
      "/languages": "http://127.0.0.1:8080"
    }
  }
});
