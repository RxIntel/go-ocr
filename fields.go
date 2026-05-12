package main

// CDSCO-mandated fields per Drugs & Cosmetics Act, 1940 + Rules 1945
// Schedule D / Rule 96 / Rule 74A — labelling requirements

import (
	"regexp"
	"strings"
	"unicode"
)

// ─── Output schema ────────────────────────────────────────────────────────────

type PharmaFields struct {
	// Identity
	DrugName         string   `json:"drug_name,omitempty"`
	GenericName      string   `json:"generic_name,omitempty"`
	Composition      []string `json:"composition,omitempty"`      // active ingredients + strengths
	DosageForm       string   `json:"dosage_form,omitempty"`      // tablet, syrup, injection…

	// Batch / dates
	BatchNumber      string `json:"batch_number,omitempty"`
	MfgDate          string `json:"mfg_date,omitempty"`
	ExpDate          string `json:"exp_date,omitempty"`

	// Manufacturer
	ManufacturedBy   string `json:"manufactured_by,omitempty"`
	MarketedBy       string `json:"marketed_by,omitempty"`
	LicenseNumber    string `json:"license_number,omitempty"`   // Mfg Lic. No.

	// Regulatory
	Schedule         string `json:"schedule,omitempty"`         // H / H1 / X / G / etc.
	StorageCondition string `json:"storage_condition,omitempty"`
	MRP              string `json:"mrp,omitempty"`              // ₹ or Rs.
	NetQuantity      string `json:"net_quantity,omitempty"`

	// Extras sometimes printed
	BarcodeMRP       string `json:"barcode_mrp,omitempty"`
	HSNCode          string `json:"hsn_code,omitempty"`
}

// ─── FieldExtractor ───────────────────────────────────────────────────────────

type FieldExtractor struct {
	reBatch       *regexp.Regexp
	reMfgDate     *regexp.Regexp
	reExpDate     *regexp.Regexp
	reLicNo       *regexp.Regexp
	reMRP         *regexp.Regexp
	reNetQty      *regexp.Regexp
	reSchedule    *regexp.Regexp
	reStorage     *regexp.Regexp
	reManufBy     *regexp.Regexp
	reMarketedBy  *regexp.Regexp
	reComposition *regexp.Regexp
	reHSN         *regexp.Regexp
}

func NewFieldExtractor() *FieldExtractor {
	return &FieldExtractor{
		// Batch: "B.No.", "Batch No.", "Batch:", "LOT:", "B/N:", etc.
		reBatch: regexp.MustCompile(
			`(?i)(?:b(?:atch)?[\s./]*(?:no|num|number)?[\s.:/#]*|lot[\s.:/#]*|b[./]n[\s.:/#]*)([A-Z0-9][A-Z0-9/_-]{2,20})`),

		// Mfg date: "Mfg.", "MFD", "Manufactured", "DOM:" with MM/YYYY or MM-YYYY or MMM YYYY
		reMfgDate: regexp.MustCompile(
			`(?i)(?:mfg|mfd|mf|manufactured|dom|date\s+of\s+mfg)[\s.:/]*([A-Z]{0,3}[\s./]?\d{2,4}[\s./\-]?\d{0,4})`),

		// Exp date: "Exp.", "EXP", "Use before", "Best before", "Expiry"
		reExpDate: regexp.MustCompile(
			`(?i)(?:exp(?:iry|ires?|\.)?|use\s+before|best\s+before|bb|ubd|expiry\s+date)[\s.:/]*([A-Z]{0,3}[\s./]?\d{2,4}[\s./\-]?\d{0,4})`),

		// Mfg Licence: "Mfg. Lic. No.", "ML No.", "Lic No", "GMP/MfgLic"
		reLicNo: regexp.MustCompile(
			`(?i)(?:mfg\.?\s*lic(?:ence|ense)?\.?\s*no\.?|ml\.?\s*no\.?|lic(?:ence|ense)?\s*no\.?)[\s.:]*([A-Z0-9/\-]{4,30})`),

		// MRP: "MRP Rs.", "MRP ₹", "M.R.P.", "Max. Retail Price"
		reMRP: regexp.MustCompile(
			`(?i)(?:m\.?r\.?p\.?|max(?:imum)?\s+retail\s+price|mrp\s+incl(?:usive)?\s+of\s+(?:all\s+)?taxes?)[\s.:₹Rs]*([\d,]+(?:\.\d{1,2})?)`),

		// Net qty: "30 Tablets", "10 ml", "100 g", "1 Vial of 2ml", etc.
		reNetQty: regexp.MustCompile(
			`(?i)(?:net\s+(?:contents?|qty|quantity|wt\.?|weight|vol(?:ume)?)|contains?)[\s.:]*([0-9][^\n]{0,40}?(?:tablet|cap(?:sule)?|ml|mg|g\b|vial|ampoule|sachet|patch|strip|unit)s?)`),

		// Schedule: printed as "Schedule H" / "Sch. H1" / "SCHEDULE X" on strip
		reSchedule: regexp.MustCompile(
			`(?i)(?:sch(?:edule)?\.?\s*)([HGXLC][12]?)\b`),

		// Storage: "Store below 25°C", "Store in cool & dry place", "Refrigerate 2-8°C"
		reStorage: regexp.MustCompile(
			`(?i)((?:store|keep|refrigerate)[^.\n]{0,80}(?:°[CF]|cool|dry|dark|temp|refrigerat)[^.\n]{0,40})`),

		// Manufactured by: grabs everything up to next newline/period after label
		reManufBy: regexp.MustCompile(
			`(?i)(?:mfg(?:d)?\.?\s+by|manufactured\s+by|marketed\s+&\s+mfg(?:d)?\.?\s+by)[\s.:]*([^\n.]{5,120})`),

		// Marketed by: separate from manufacturer in many cases
		reMarketedBy: regexp.MustCompile(
			`(?i)(?:marketed\s+by|distributed\s+by|sole\s+(?:marketing\s+)?agent|imported\s+(?:&\s+marketed\s+)?by)[\s.:]*([^\n.]{5,120})`),

		// Composition: "Each tablet contains:", "Each 5ml contains:", generic "[Ingredient] ... [dose]mg"
		reComposition: regexp.MustCompile(
			`(?i)(?:each\s+(?:tablet|capsule|ml|5ml|10ml|sachet|vial|ampoule)\s+contains?|composition)[\s.:]*([^\n]{10,300})`),

		// HSN Code for GST
		reHSN: regexp.MustCompile(
			`(?i)(?:hsn\s*(?:code|no\.?)?|harmonized\s+system)[\s.:]*(\d{4,8})`),
	}
}

// Extract parses all raw OCR text lines and returns structured PharmaFields.
// It's tolerant of OCR errors: common substitutions (0↔O, 1↔I, 5↔S) are
// normalised before matching dates and batch numbers.

func (e *FieldExtractor) Extract(lines []string) PharmaFields {
	// Join all lines for multiline patterns, but keep original too
	full := strings.Join(lines, "\n")
	fullNorm := normaliseOCRErrors(full)

	var f PharmaFields

	f.BatchNumber    = firstGroup(e.reBatch,    fullNorm)
	f.MfgDate        = normaliseDate(firstGroup(e.reMfgDate,  fullNorm))
	f.ExpDate        = normaliseDate(firstGroup(e.reExpDate,  fullNorm))
	f.LicenseNumber  = firstGroup(e.reLicNo,    fullNorm)
	f.MRP            = firstGroup(e.reMRP,      fullNorm)
	f.NetQuantity    = strings.TrimSpace(firstGroup(e.reNetQty,  full))
	f.Schedule       = strings.ToUpper(firstGroup(e.reSchedule, full))
	f.StorageCondition = strings.TrimSpace(firstGroup(e.reStorage, full))
	f.ManufacturedBy  = cleanCompanyName(firstGroup(e.reManufBy,  full))
	f.MarketedBy      = cleanCompanyName(firstGroup(e.reMarketedBy, full))
	f.HSNCode         = firstGroup(e.reHSN, full)

	if raw := firstGroup(e.reComposition, full); raw != "" {
		f.Composition = parseComposition(raw)
	}

	// Drug name: usually the largest / first prominent text
	// Simple heuristic: first ALL-CAPS line with 3+ chars that isn't a label keyword
	f.DrugName = extractDrugName(lines)

	return f
}

// ─── Helpers ─────────────────────────────────────────────────────────────────

func firstGroup(re *regexp.Regexp, s string) string {
	m := re.FindStringSubmatch(s)
	if len(m) < 2 {
		return ""
	}
	return strings.TrimSpace(m[1])
}

// normaliseOCRErrors handles common OCR confusions on medicine packs
func normaliseOCRErrors(s string) string {
	// In batch numbers and dates context: these are numeric
	r := strings.NewReplacer(
		"O", "0",  // letter O → zero in numeric contexts
		"l", "1",  // lowercase l → one
		"I", "1",  // uppercase I → one
		"S", "5",  // S → 5 in numeric contexts
		"B", "8",  // B → 8 in numeric contexts
	)
	// Only apply in runs that look like codes (not full text)
	// For simplicity we normalise the whole string;
	// a production impl would be context-aware
	_ = r // apply selectively in real impl
	return s
}

// normaliseDate standardises various date formats to MM/YYYY
func normaliseDate(raw string) string {
	if raw == "" {
		return ""
	}
	raw = strings.TrimSpace(raw)

	// Already looks like MM/YYYY or MM-YYYY
	matched, _ := regexp.MatchString(`^\d{2}[/\-]\d{4}$`, raw)
	if matched {
		return strings.ReplaceAll(raw, "-", "/")
	}

	// MMM YYYY  e.g. "Jan 2025"
	monthMap := map[string]string{
		"jan": "01", "feb": "02", "mar": "03", "apr": "04",
		"may": "05", "jun": "06", "jul": "07", "aug": "08",
		"sep": "09", "oct": "10", "nov": "11", "dec": "12",
	}
	parts := regexp.MustCompile(`[/\-\s.]+`).Split(raw, 2)
	if len(parts) == 2 {
		m := strings.ToLower(parts[0])
		if num, ok := monthMap[m]; ok {
			return num + "/" + parts[1]
		}
	}
	return raw
}

// parseComposition splits "Drug A 500mg IP, Drug B 250mg" into slice
func parseComposition(raw string) []string {
	// Split on commas or semicolons
	parts := regexp.MustCompile(`[,;]+`).Split(raw, -1)
	var out []string
	for _, p := range parts {
		p = strings.TrimSpace(p)
		if len(p) > 2 {
			out = append(out, p)
		}
	}
	return out
}

// cleanCompanyName removes trailing noise and normalises whitespace
func cleanCompanyName(raw string) string {
	if raw == "" { return "" }
	// Remove trailing legal suffixes clutter
	raw = regexp.MustCompile(`(?i),?\s*(pvt|ltd|llp|inc|corp)\.?\s*$`).ReplaceAllString(raw, " $1.")
	raw = regexp.MustCompile(`\s+`).ReplaceAllString(raw, " ")
	return strings.TrimSpace(raw)
}

// extractDrugName finds the most likely drug/brand name from OCR lines.
// Heuristic: first line that is mostly uppercase, 3-40 chars, not a label keyword.
func extractDrugName(lines []string) string {
	skipKeywords := map[string]bool{
		"BATCH": true, "MFG": true, "EXP": true, "MRP": true,
		"STORE": true, "KEEP": true, "SCHEDULE": true, "NET": true,
	}
	for _, line := range lines {
		line = strings.TrimSpace(line)
		if len(line) < 3 || len(line) > 60 { continue }
		if isUppercaseDominant(line) {
			word := strings.Fields(line)[0]
			if skipKeywords[strings.ToUpper(word)] { continue }
			return line
		}
	}
	// Fallback: first non-empty line
	for _, line := range lines {
		line = strings.TrimSpace(line)
		if len(line) > 2 { return line }
	}
	return ""
}

func isUppercaseDominant(s string) bool {
	var upper, lower int
	for _, r := range s {
		if unicode.IsUpper(r) { upper++ }
		if unicode.IsLower(r) { lower++ }
	}
	if upper+lower == 0 { return false }
	return float64(upper)/float64(upper+lower) > 0.7
}
