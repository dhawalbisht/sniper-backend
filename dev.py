import asyncio
import json
import csv
import re
import random
import datetime
import logging
import sys
from typing import List
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_core.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain_openai import ChatOpenAI
from browser_use import Agent, Controller, BrowserSession
from langchain_google_genai import ChatGoogleGenerativeAI
load_dotenv()
# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Browser session configuration
profile = BrowserSession(
    executable_path='C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
    user_data_dir='D:\\Projects\\chrome-profile-copy',
)   

# Load environment variables
load_dotenv()

# Define output model for leads
class Lead(BaseModel):
    name: str
    website: str
    email: str = ""
    phone: str = ""
    location: str = ""
    services: str = ""
    category: str

class Leads(BaseModel):
    leads: List[Lead]

# Initialize controller with output model
controller = Controller(output_model=Leads)

from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0,
    max_tokens=None,
    timeout=None,
    max_retries=2,
)
# # Initialize LLM for general use
# llm = ChatGoogleGenerativeAI(
#     model="gemini-2.0-flash",
#     temperature=0.3,
#     max_tokens=None,
#     timeout=15,
#     max_retries=2,
# )


def generate_dorks_and_save() -> dict:
    """Generate Google Dork queries based on user input and save to a JSON file."""
    user_input = input(
        "📝 Describe your business needs (e.g., 'I want to find clients in Mumbai looking for interior design services, targeting homeowners and real estate agents'):\n> "
    ).strip()

    extraction_prompt = PromptTemplate(
        input_variables=["user_input"],
        template="""You are an intelligent assistant that extracts structured fields from a business description. Correct typos and normalize short forms (e.g., 'web dev' to 'web development', 'moble dev' to 'mobile development') to ensure accurate, professional terms. Include relevant terms based on the client's description.

        Extract the following REQUIRED fields:
        - location (city or region, empty if not specified)
        - services (comma-separated, specific, corrected terms)
        - target_audience (who they want to reach)

        OPTIONAL fields (include if mentioned):
        - company_size
        - budget_indicators

        Input:
        "{user_input}"

        Respond ONLY in strict JSON format with all fields, using empty strings for missing optional fields:
        {{
        "location": "...",
        "services": "...",
        "target_audience": "...",
        "company_size": "",
        "decision-maker title": "",
        "budget_indicators": ""
        }}
        """
    )

    chain_extract = LLMChain(prompt=extraction_prompt, llm=llm)
    try:
        result = chain_extract.invoke({"user_input": user_input})
        raw = result["text"] if isinstance(result, dict) else result
        logger.info("Extraction Output: %s", raw)

        cleaned = re.sub(r"```(?:json)?\s*", "", raw).strip()
        parsed = json.loads(cleaned)
    except Exception as e:
        logger.error("Failed to extract structured details: %s", e)
        return {}

    location = parsed["location"].strip().lower().replace(" ", "_")
    services = parsed["services"].strip()
    target_audience = parsed["target_audience"].strip()
    json_key = f"{location}_{services.replace(' ', '_')}_clients"

    llm_dork = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0,
        max_tokens=None,
        timeout=None,
        max_retries=2,
    )

    dork_prompt = PromptTemplate(
        input_variables=["services", "location", "target_audience"],
        template="""You are an elite OSINT and lead-generation expert specialized in crafting Google Dork queries to uncover direct contact information. Your task is to generate **50 precise Google Dork queries** that uncover **emails, phone numbers**, and **business/social presence** across multiple platforms.

### 🎯 Input Parameters:
- **Industry / Services**: {services}
- **Location**: {location}
- **Target Audience**: {target_audience}

---

### 🧠 Strategy:
Focus on platforms and keyword combinations that maximize the exposure of direct contact details. Your Dorks should prioritize:

- `"@gmail.com"` | `"@yahoo.com"` | `"@outlook.com"` | `"@hotmail.com"` | `"email"` | `"phone"` | `"contact us"` | `"reach out"` | `intext:"mailto:"` | `intext:"tel:"`
- Decision-makers and professionals like: `"agent"`, `"consultant"`, `"specialist"`, `"CEO"`, `"founder"`, `"manager"`

---

### 📌 Target Sources and Example Query Structures:

#### 🔵 **Social Media**
- site:linkedin.com/in "{services}" "{location}" "email" OR "phone"
- site:instagram.com "{services}" "@gmail.com" OR "@yahoo.com"
- site:twitter.com "{services}" "@gmail.com" OR "@outlook.com"
- site:facebook.com "{services}" "contact us" OR "@gmail.com"

#### 🟢 **Business & Service Directories**
- site:yelp.com "{services}" "{location}" "contact us" OR "phone"
- site:sortlist.com "{services}" "{location}" "email"
- site:designrush.com "{services}" "contact" OR "email"
- site:manta.com "{services}" "{location}" "email" OR "phone"
- site:superpages.com "{services}" "phone" OR "contact"
- site:goodfirms.co "{services}" "email" OR "contact"
- site:clutch.co "{services}" "{location}" intext:"email"
- site:bark.com "{services}" "phone number"
- site:angel.co "{services}" "contact" OR "email"
- site:crunchbase.com "{services}" "email" OR "contact"
- site:startupstash.com "{services}" "contact"
- site:producthunt.com "{services}" "email" OR "phone"
- site:betalist.com "{services}" "contact us"
- site:ycombinator.com "{services}" "contact" OR "email"

#### 🟣 **Leak / Signal Patterns (Loose Web Search)**
- intext:"{services}" intext:"@gmail.com" OR intext:"@yahoo.com"
- inurl:{services} intext:"contact" OR "reach out"
- intitle:"{services}" ("email" OR "phone number") "{location}"
- intext:"contact us" "{services}" site:.com
- site:.com intext:"{services}" "@gmail.com" OR "@outlook.com"

---

### 📋 Final Output Requirements:
- **Exactly 50 Google Dork queries**
- Include at least:
  - 20 from **business/service directories**
  - 10 from **social media**
  - 10 from **intext/inurl/title-based leak patterns**
- Each query must be **under 120 characters**
- **Plain text output only** — no numbering, no comments
- **Priority is uncovering email addresses and phone numbers**

---

### ✅ Sample Output Format (Plain Text Only):

        """
    )

    chain_dork = LLMChain(prompt=dork_prompt, llm=llm_dork)
    try:
        result = chain_dork.invoke({
            "services": services,
            "location": location.replace("_", " "),
            "target_audience": target_audience,
            "company_size": "",
            "budget_indicators": "",
            "decision-maker title": ""
        })
        dorks_text = result.get("text", result) if isinstance(result, dict) else result
        dork_list = [line.lstrip("-• ").strip() for line in dorks_text.strip().split("\n") if line.strip()]

        output_dict = {
            "created_at": datetime.datetime.now().isoformat(),
            "dorks": {json_key: dork_list}
        }

        output_dir = Path("output")
        output_dir.mkdir(exist_ok=True)
        filepath = output_dir / "generated_dorks.json"
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(output_dict, f, indent=2)

        logger.info("Dorks saved with timestamp in %s", filepath)
        for i, dork in enumerate(dork_list, 1):
            print(f"{i:02d}. {dork}")
        return output_dict
    except Exception as e:
        logger.error("Failed to generate dorks: %s", e)
        return {}

# Task template for scraping
task_template = """
Your objective is to comprehensively scrape company leads for the {category} industry using:
{dork}

INSTRUCTIONS:
1. Perform Google search using the provided dork
2. If CAPTCHA appears try to solve it:
   - Describe it in detail
   - Note the URL where it appeared
   - Skip this dork entirely (don't proceed to next pages)
3. Extraction process (don't visit links, extract from available data):
   a. On the current page:
      - Extract ALL available leads without skipping any
      - Continue scraping until no more leads are detectable
   b. Only after completely scraping current page:
      - Move to next page if available (max 2 pages total)
      - Repeat the exhaustive extraction process
4. For each result extract these details (if available):
   - Company name (from title, snippet, or visible text)
   - Website URL (primary link or profile links)
   - All visible contact information:
     * Email addresses
     * Phone numbers
   - Physical location (any address or geographic reference)
   - Services/products offered (inferred from context)
   - Category: "{category}" (as provided)
   - Page number where lead was found (1 or 2)

DATA QUALITY REQUIREMENTS:
- Extract ALL available data points from each lead
- Never skip a lead unless completely empty/no data
- Include partial leads (mark missing fields as "N/A")
- For contacts: extract ALL found emails/phones
- Verify URLs are clickable/complete

OUTPUT FORMAT:
Return structured JSON with:
- "search_dork": the dork used
- "category": the provided category
- "page_count": number of pages scraped (0 if CAPTCHA)
- "leads": array of all found leads
- "captcha_encountered": boolean (true if blocked)
- "captcha_details": description if encountered

Return ALL valid data, prioritizing completeness over perfection. Only skip if CAPTCHA appears.
"""

def normalize_lead(lead_data: dict, category: str) -> Lead:
    """Normalize raw lead data into a Lead model."""
    return Lead(
        name=lead_data.get("name", "") or lead_data.get("company_name", "") or "",
        website=lead_data.get("website", "") or lead_data.get("url", "") or "",
        email=lead_data.get("email", "") or "",
        phone=lead_data.get("phone", "") or lead_data.get("contact_number", "") or "",
        location=lead_data.get("location", "") or "",
        services=", ".join(lead_data.get("services", [])) if isinstance(lead_data.get("services"), list) else lead_data.get("services", ""),
        category=category
    )

async def process_dork(category: str, dork: str, is_first_dork: bool) -> List[Lead]:
    """Process a single Google Dork query and extract leads."""
    task = task_template.format(category=category, dork=dork)
    agent = Agent(
        browser_session=profile,
        task=task,
        controller=controller,
        
        use_vision=False
    )
    try:
        history = await agent.run()
        if any("captcha" in str(e).lower() for e in history.errors()):
            logger.warning("CAPTCHA encountered for %s - %s", category, dork)
            return []
        leads = extract_leads_from_history(history, category)
        result = history.final_result()
        if result:
            try:
                parsed = Leads.model_validate_json(result)
                leads.extend([normalize_lead(lead.dict(), category) for lead in parsed.leads])
            except Exception as e:
                logger.error("Failed to parse final result for %s - %s: %s", category, dork, e)
        return leads
    except Exception as e:
        logger.error("Error processing %s - %s: %s", category, dork, e)
        return []

def extract_leads_from_history(history, category: str) -> List[Lead]:
    """Extract leads from browser history."""
    leads = []
    for content in history.extracted_content():
        logger.debug("Extracted content: %s", content)
        try:
            data = json.loads(content)
            if isinstance(data, dict) and "leads" in data:
                for item in data.get("leads", []):
                    leads.append(normalize_lead(item, category))
            elif isinstance(data, dict):
                leads.append(normalize_lead(data, category))
            elif isinstance(data, list):
                for item in data:
                    leads.append(normalize_lead(item, category))
        except json.JSONDecodeError:
            continue
    logger.info("Total leads extracted from history: %d", len(leads))
    return leads

def save_leads(leads: List[Lead], filename: str = 'leads.csv', is_first_write: bool = False) -> None:
    """Save leads to a CSV file."""
    try:
        mode = 'w' if is_first_write else 'a'
        with open(filename, mode, newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=Lead.__fields__.keys())
            if is_first_write:
                writer.writeheader()
            writer.writerows([lead.dict() for lead in leads])
        logger.info("Saved %d leads to %s", len(leads), filename)
    except Exception as e:
        logger.error("Failed to save leads: %s", e)

async def main():
    """Main function to generate dorks and process leads."""
    dorks_data = generate_dorks_and_save()
    if not dorks_data:
        logger.error("No dorks generated. Exiting.")
        return

    try:
        with open('output/generated_dorks.json', 'r', encoding='utf-8') as file:
            dorks_file_data = json.load(file)
        logger.info("Dorks file created at: %s", dorks_file_data.get('created_at', 'Unknown'))
    except Exception as e:
        logger.error("Failed to read dorks file: %s", e)
        return

    all_dorks = [(category, dork) for category, dorks in dorks_file_data.get("dorks", {}).items() for dork in dorks]
    random.shuffle(all_dorks)
    all_leads = []
    is_first_dork = True

    for category, dork in all_dorks:
        logger.info("Processing: %s - %s", category, dork)
        sys.stdout.flush()
        leads = await process_dork(category, dork, is_first_dork)
        logger.info("Leads found: %d", len(leads))
        if leads:
            save_leads(leads, is_first_write=is_first_dork)
            all_leads.extend(leads)
            is_first_dork = False
        delay = random.randint(10, 30)
        logger.info("Waiting %ds... (Total leads: %d)", delay, len(all_leads))
        await asyncio.sleep(delay)
        if len(all_leads) >= 1000:
            break

    if all_leads:
        logger.info("Summary:")
        logger.info("Total leads collected: %d", len(all_leads))
        logger.info("Unique categories: %d", len(set(lead.category for lead in all_leads)))
        logger.info("Sample leads:")
        for lead in random.sample(all_leads, min(5, len(all_leads))):
            logger.info("%s: %s - %s", lead.category, lead.name, lead.website)
    else:
        logger.info("No leads collected")

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as e:
        logger.error("Fatal error: %s", e)
        sys.exit(1)