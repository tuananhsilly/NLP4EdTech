import { useState } from "react";

import { AskPage } from "./AskPage";
import { PracticePage } from "./PracticePage";

type Tab = "practice" | "ask";

export function App() {
  const [tab, setTab] = useState<Tab>("practice");
  return (
    <main>
      <h1>Học phân số</h1>
      <nav className="tabs" role="tablist">
        <button role="tab" aria-selected={tab === "practice"} onClick={() => setTab("practice")}>
          Luyện tập
        </button>
        <button role="tab" aria-selected={tab === "ask"} onClick={() => setTab("ask")}>
          Hỏi đáp
        </button>
      </nav>
      {/* Both stay mounted, so switching tabs keeps the session and the last answer */}
      <div hidden={tab !== "practice"}>
        <PracticePage />
      </div>
      <div hidden={tab !== "ask"}>
        <AskPage />
      </div>
    </main>
  );
}
