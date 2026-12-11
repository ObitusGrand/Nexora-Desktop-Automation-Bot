import React from "react";
import { createRoot } from "react-dom/client";
import "../shared/glass.css";
import "./overlay.css";
import OverlayApp from "./OverlayApp";

createRoot(document.getElementById("root")).render(
  <React.StrictMode>
    <OverlayApp />
  </React.StrictMode>
);
