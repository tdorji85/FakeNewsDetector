import { Route, Routes } from "react-router-dom";
import Detect from "./pages/Detect.jsx";
import Home from "./pages/Home.jsx";

export default function App() {
  return (
    <Routes>
      <Route path="/" element={<Home />} />
      <Route path="/detect" element={<Detect />} />
    </Routes>
  );
}
