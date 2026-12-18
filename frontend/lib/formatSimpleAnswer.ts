import type { AgentResult, ChatMessage, StructuredInsight } from "./types";

export interface SimpleBotAnswer {
  mainText: string;
  bullets?: string[];
  explanationText?: string | null;
  noteText: string | null;
}

function cleanTechnicalNoise(raw: string): string {
  return raw
    .replace(/\[EV-\d+(?:,\s*EV-\d+)*\]\s*/gi, "")
    .replace(/Direct match\s*[—-]\s*Direct headcount & [A-Za-z_]+ rate for /gi, "")
    .replace(/Observed numeric comparison\s*[—-]\s*/gi, "")
    .replace(/In the active scope \(n=[^)]+\),?\s*/gi, "")
    .replace(/\bDepartment:\s*/g, "")
    .replace(/\bOverTime:\s*Yes\b/g, "employees working overtime")
    .replace(/\bOverTime:\s*No\b/g, "employees without overtime")
    .replace(/\s*\(\d+\/\d+\)\s*/g, " ")
    .replace(/\s{2,}/g, " ")
    .replace(/\s+\./g, ".")
    .trim();
}

function tryExtractSalaryBullets(patterns: string[], userQuestion?: string): string[] | null {
  const joined = patterns.join(" ");
  if (!/\b(salary|salaries|income|monthlyincome|pay|compare)\b/i.test(userQuestion || "") && !/MonthlyIncome/i.test(joined)) {
    return null;
  }
  const noMatch = joined.match(/Attrition=No:\s*median=([0-9,.]+)/i);
  const yesMatch = joined.match(/Attrition=Yes:\s*median=([0-9,.]+)/i);
  if (noMatch && yesMatch) {
    const fmt = (s: string) => Number(s.replace(/,/g, "")).toLocaleString();
    return [
      `Stayed: Median income ${fmt(noMatch[1])}.`,
      `Left: Median income ${fmt(yesMatch[1])}.`,
    ];
  }
  return null;
}

function formatWhyFactorBullet(line: string): string {
  const cleaned = cleanTechnicalNoise(line);
  return cleaned
    .replace(/^Overtime\s*\(Yes\):/i, "Overtime:")
    .replace(/^Overtime\s*\(No\):/i, "No Overtime:")
    .replace(/^Within Department, highest rate is\s*/i, "Department: ")
    .replace(/^In Department, highest rate is\s*/i, "Department: ");
}

export function formatSimpleInsight(
  insight: StructuredInsight | undefined,
  options?: { intent?: string; userQuestion?: string; fallbackText?: string }
): SimpleBotAnswer {
  if (!insight) {
    return {
      mainText: options?.fallbackText || "How can I help you explore the HR data today?",
      noteText: null,
    };
  }

  if (insight.is_conversational) {
    return {
      mainText:
        insight.conversational_reply ||
        insight.observed_patterns?.[0] ||
        options?.fallbackText ||
        "Hello! How are you doing today?",
      noteText: null,
    };
  }

  if (options?.intent === "privacy_blocked") {
    const reason = (insight.fallback_reason || insight.unverified_assumptions?.[0] || "").trim();
    if (/insufficient data/i.test(reason)) {
      return { mainText: reason, noteText: null };
    }
    if (/personal contact|phone|email|address/i.test(reason)) {
      return {
        mainText: "This information is not available, and personal contact details cannot be disclosed.",
        noteText: null,
      };
    }
    return {
      mainText: "This information cannot be shared for privacy and security reasons.",
      noteText: "Please ask about overall departments, job roles, overtime, or general trends instead.",
    };
  }

  if (insight.insufficient_data) {
    const rawReason = insight.limitations?.[0] || insight.observed_patterns?.[0] || "";
    const cleaned = cleanTechnicalNoise(rawReason).trim();
    if (/^insufficient data to answer this question/i.test(cleaned)) {
      return { mainText: cleaned, noteText: null };
    }
    return {
      mainText: cleaned
        ? `Insufficient data to answer this question. ${cleaned.replace(/^Insufficient Data:\s*/i, "")}`
        : "Insufficient data to answer this question.",
      noteText: null,
    };
  }

  // Policy RAG question
  if (insight.policy_citations && insight.policy_citations.length > 0) {
    const firstCitation = insight.policy_citations[0]
      .replace(/^\[[^\]]+\]\s*/, "")
      .trim();
    const firstObs = insight.observed_patterns?.[0] ? cleanTechnicalNoise(insight.observed_patterns[0]) : "";
    return {
      mainText: firstObs || firstCitation,
      noteText: firstObs && firstCitation && !firstObs.includes(firstCitation.slice(0, 20)) ? firstCitation : null,
    };
  }

  // Salary comparison bullets
  const salaryBullets = tryExtractSalaryBullets(insight.observed_patterns || [], options?.userQuestion);
  if (salaryBullets) {
    return {
      mainText: "Salary Comparison",
      bullets: salaryBullets,
      noteText: null,
    };
  }

  const cleanedPatterns = (insight.observed_patterns || [])
    .map(cleanTechnicalNoise)
    .filter(Boolean);

  const qLow = (options?.userQuestion || "").toLowerCase();
  const isWhyLeaving =
    options?.intent === "assumptions_check" &&
    /\b(why|reason|reasons|leaving|resign|factors|linked|yen)\b/.test(qLow) &&
    !/\b(assumption|cannot be verified|unverified)\b/.test(qLow);

  // Multi-finding answer for "Why are employees leaving?"
  if (isWhyLeaving && cleanedPatterns.length >= 2) {
    const bullets = cleanedPatterns.slice(0, 4).map(formatWhyFactorBullet);
    const hasOt = bullets.some((b) => /overtime/i.test(b));
    const hasWlb = bullets.some((b) => /work-life balance/i.test(b));
    let explanationText = "Higher attrition appears in these employee groups in the current view.";
    if (hasOt && hasWlb) {
      explanationText =
        "Employees working overtime and those reporting poor work-life balance show higher attrition rates.";
    } else if (hasOt) {
      explanationText = "Employees working overtime show higher attrition rates in the current view.";
    }
    return {
      mainText: "Main Findings",
      bullets,
      explanationText,
      noteText: "These are statistical patterns, not confirmed resignation reasons.",
    };
  }

  // Unverified assumptions question
  if (options?.intent === "assumptions_check" && insight.unverified_assumptions.length > 0) {
    return {
      mainText: "What Cannot Be Confirmed",
      bullets: insight.unverified_assumptions.slice(0, 3),
      noteText: "The dataset shows observed patterns only, not root causes.",
    };
  }

  const specificFinding = cleanedPatterns.find(
    (p) => !/^the (positive|attrition) rate is/i.test(p) && !/^overall attrition is/i.test(p)
  );
  const mainText =
    specificFinding ||
    cleanedPatterns[0] ||
    "No matching patterns were found for the current filters.";

  return { mainText, noteText: null };
}

export function formatSimpleChatMessage(msg: ChatMessage, prevUserQuestion?: string): SimpleBotAnswer {
  return formatSimpleInsight(msg.insight, {
    intent: msg.intent,
    userQuestion: prevUserQuestion,
    fallbackText: msg.content,
  });
}

export function formatSimpleAgentResult(res: AgentResult): SimpleBotAnswer {
  return formatSimpleInsight(res.insight, {
    intent: res.intent,
    userQuestion: res.question,
  });
}
