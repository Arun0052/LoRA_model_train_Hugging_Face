import os
import time
import requests
import json
import csv
from selenium import webdriver
from selenium.webdriver.firefox.service import Service
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException, NoSuchElementException
from webdriver_manager.firefox import GeckoDriverManager
import urllib.parse
from urllib.parse import urljoin
import re


class NikeShoeScraper:
    def __init__(self, output_dir="nike_shoes_data"):
        self.output_dir = output_dir
        self.images_dir = os.path.join(output_dir, "images")
        self.setup_directories()
        self.driver = None
        self.scraped_data = []

    def setup_directories(self):
        """Create necessary directories"""
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.images_dir, exist_ok=True)

    def setup_driver(self):
        """Setup Firefox driver with optimal settings"""
        # options = Options()
        # # options.add_argument('--headless')  # Uncomment for headless mode
        # options.add_argument('--no-sandbox')
        # options.add_argument('--disable-dev-shm-usage')
        # options.add_argument('--disable-gpu')
        # options.add_argument('--window-size=1920,1080')

        # # Download preferences
        # options.set_preference("browser.download.folderList", 2)
        # options.set_preference("browser.download.dir", self.images_dir)
        # options.set_preference("browser.helperApps.neverAsk.saveToDisk", "image/jpeg,image/png,image/gif,image/webp")

        # service = Service(GeckoDriverManager().install())
        self.driver = webdriver.Firefox()
        return self.driver

    def extract_shoe_details(self, title_text, alt_text=""):
        """Extract model, color, style, material from image text"""
        text = f"{title_text} {alt_text}".lower()

        details = {
            'model': 'Unknown',
            'color': 'Unknown',
            'style': 'Unknown',
            'material': 'Unknown'
        }

        # Common Nike models
        models = [
            'air force 1', 'air force', 'af1',
            'air jordan', 'jordan', 'aj1', 'aj4', 'aj11',
            'air max', 'air max 90', 'air max 97', 'air max 270',
            'dunk', 'dunk low', 'dunk high',
            'blazer', 'cortez', 'pegasus',
            'react', 'zoom', 'vapormax',
            'revolution', 'tanjun', 'roshe'
        ]

        # Colors
        colors = [
            'black', 'white', 'red', 'blue', 'green', 'yellow', 'orange',
            'pink', 'purple', 'gray', 'grey', 'brown', 'navy', 'royal',
            'neon', 'metallic', 'gold', 'silver', 'multicolor', 'rainbow'
        ]

        # Styles
        styles = [
            'high top', 'low top', 'mid top', 'slip on', 'lace up',
            'basketball', 'running', 'casual', 'athletic', 'sports',
            'lifestyle', 'training', 'skateboarding', 'tennis'
        ]

        # Materials
        materials = [
            'leather', 'canvas', 'suede', 'mesh', 'knit', 'flyknit',
            'synthetic', 'rubber', 'fabric', 'textile', 'patent',
            'nubuck', 'premium', 'recycled'
        ]

        # Extract model
        for model in models:
            if model in text:
                details['model'] = model.title()
                break

        # Extract color
        found_colors = [color for color in colors if color in text]
        if found_colors:
            details['color'] = ', '.join([color.title() for color in found_colors[:3]])

        # Extract style
        for style in styles:
            if style in text:
                details['style'] = style.title()
                break

        # Extract material
        found_materials = [material for material in materials if material in text]
        if found_materials:
            details['material'] = ', '.join([material.title() for material in found_materials[:2]])

        return details

    def download_image(self, img_url, filename):
        """Download image from URL"""
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }
            response = requests.get(img_url, headers=headers, timeout=10)
            response.raise_for_status()

            img_path = os.path.join(self.images_dir, filename)
            with open(img_path, 'wb') as f:
                f.write(response.content)

            return img_path
        except Exception as e:
            print(f"Error downloading {img_url}: {e}")
            return None

    def scrape_nike_official(self):
        """Scrape Nike's official website"""
        print("Scraping Nike official website...")

        nike_urls = [
            "https://www.nike.com/w/mens-shoes-nik1zy7ok",
            # "https://www.nike.com/w/womens-shoes-5e1x6zy7ok",
            # "https://www.nike.com/w/shoes-y7ok"
        ]

        for url in nike_urls:
            try:
                self.driver.get(url)
                time.sleep(5)

                # Scroll to load more products
                for i in range(3):
                    self.driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
                    time.sleep(2)

                # Find product cards
                products = self.driver.find_elements(By.CSS_SELECTOR, "[data-testid='product-card']")

                for idx, product in enumerate(products[:45]):  # Limit to 20 per page
                    try:
                        # Get image
                        img_element = product.find_element(By.TAG_NAME, "img")
                        img_src = img_element.get_attribute("src")
                        caption=products[idx].text
                        # Get product details
                        # title_element = product.find_element(By.CSS_SELECTOR, "[data-testid='product-card__link-overlay']")
                        # title = title_element.text if title_element else f"Nike Shoe {idx}"
                        #
                        # subtitle_element = product.find_elements(By.CSS_SELECTOR,
                        #                                          "[data-testid='product-card__subtitle']")
                        # subtitle = subtitle_element[0].text if subtitle_element else ""
                        #
                        # price_element = product.find_elements(By.CSS_SELECTOR, "[data-testid='product-price']")
                        # price = price_element[0].text if price_element else "Price not available"
                        #
                        # # Extract details
                        # shoe_details = self.extract_shoe_details(f"{title} {subtitle}")

                        # Create filename
                        # safe_title = re.sub(r'[^\w\s-]', '', title)[:50]

                        filename = f"nike_{idx}.jpg"

                        # Download image
                        if img_src and img_src.startswith('http'):
                            img_path = self.download_image(img_src, filename)

                            if img_path:
                                # Create combined caption
                                # caption = f"Model: {shoe_details['model']}, Color: {shoe_details['color']}, Style: {shoe_details['style']}, Material: {shoe_details['material']}"

                                self.scraped_data.append({
                                    'filename': filename,
                                    'caption':caption,
                                    # 'title': title,
                                    # 'subtitle': subtitle,
                                    # 'price': price,
                                    # 'model': shoe_details['model'],
                                    # 'color': shoe_details['color'],
                                    # 'style': shoe_details['style'],
                                    # 'material': shoe_details['material'],
                                    # 'combined_caption': caption,
                                    # 'image_url': img_src,
                                    # 'local_path': img_path,
                                    # 'source': 'Nike Official'
                                })

                                # print(f"Scraped: {title} - {caption}")

                    except Exception as e:
                        print(f"Error processing product {idx}: {e}")
                        continue

            except Exception as e:
                print(f"Error scraping Nike URL {url}: {e}")

    def scrape_unsplash_nike_shoes(self):
        """Scrape Nike shoes from Unsplash (free to use)"""
        print("Scraping Unsplash for Nike shoes...")

        search_terms = ['nike+shoes', 'nike+sneakers', 'nike+air+force', 'nike+jordan']

        for term in search_terms:
            try:
                url = f"https://unsplash.com/s/photos/{term}"
                self.driver.get(url)
                time.sleep(3)

                # Scroll to load more images
                for i in range(3):
                    self.driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
                    time.sleep(2)

                # Find images
                images = self.driver.find_elements(By.CSS_SELECTOR, "img[srcset]")

                for idx, img in enumerate(images[:10]):  # Limit per search term
                    try:
                        img_src = img.get_attribute("src")
                        alt_text = img.get_attribute("alt") or f"Nike shoes {idx}"

                        if img_src and 'nike' in alt_text.lower():
                            shoe_details = self.extract_shoe_details(alt_text)

                            filename = f"unsplash_{term}_{idx}_{shoe_details['model'].replace(' ', '_')}.jpg"
                            img_path = self.download_image(img_src, filename)

                            if img_path:
                                caption = f"Model: {shoe_details['model']}, Color: {shoe_details['color']}, Style: {shoe_details['style']}, Material: {shoe_details['material']}"

                                self.scraped_data.append({
                                    'filename': filename,
                                    'title': alt_text,
                                    'subtitle': '',
                                    'price': 'Free Image',
                                    'model': shoe_details['model'],
                                    'color': shoe_details['color'],
                                    'style': shoe_details['style'],
                                    'material': shoe_details['material'],
                                    'combined_caption': caption,
                                    'image_url': img_src,
                                    'local_path': img_path,
                                    'source': 'Unsplash'
                                })

                                print(f"Scraped from Unsplash: {alt_text}")

                    except Exception as e:
                        print(f"Error processing Unsplash image {idx}: {e}")
                        continue

            except Exception as e:
                print(f"Error scraping Unsplash term {term}: {e}")

    def save_data(self):
        """Save all scraped data to files"""
        if not self.scraped_data:
            print("No data to save!")
            return

        # Save to JSON
        json_path = os.path.join(self.output_dir, "nike_shoes_data.json")
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(self.scraped_data, f, indent=2, ensure_ascii=False)

        # Save to CSV
        csv_path = os.path.join(self.output_dir, "nike_shoes_data.csv")
        if self.scraped_data:
            fieldnames = self.scraped_data[0].keys()
            with open(csv_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(self.scraped_data)

        # Save captions only
        captions_path = os.path.join(self.output_dir, "captions.txt")
        with open(captions_path, 'w', encoding='utf-8') as f:
            for item in self.scraped_data:
                f.write(f"{item['filename']}: {item['combined_caption']}\n")

        print(f"\nData saved:")
        print(f"- JSON: {json_path}")
        print(f"- CSV: {csv_path}")
        print(f"- Captions: {captions_path}")
        print(f"- Images: {self.images_dir}")

    def run(self):
        """Main execution method"""
        print("Starting Nike shoe scraper...")

        try:
            self.setup_driver()

            # Scrape from multiple sources
            self.scrape_nike_official()
            # self.scrape_unsplash_nike_shoes()

            # Save all data
            self.save_data()

            print(f"\nScraping completed!")
            print(f"Total images scraped: {len(self.scraped_data)}")

        except Exception as e:
            print(f"Error during scraping: {e}")

        finally:
            if self.driver:
                self.driver.quit()


def main():
    """Main function with user options"""
    print("Nike Shoes Scraper")
    print("==================")
    print("This scraper will collect Nike shoe images with detailed captions")
    print("including model, color, style, and material information.\n")

    # User configuration
    output_dir = input("Enter output directory name (default: nike_shoes_data): ").strip()
    if not output_dir:
        output_dir = "nike_shoes_data"

    # Initialize and run scraper
    scraper = NikeShoeScraper(output_dir)
    scraper.run()

    # Custom configuration
    # scraper = NikeShoeScraper(output_dir="custom_folder")
    # scraper.setup_driver()
    #
    # # Scrape specific sources
    # scraper.scrape_nike_official()
    # scraper.scrape_unsplash_nike_shoes()

    # Save data
    scraper.save_data()
    print(f"\nAll data saved in '{output_dir}' directory")
    print("Check the following files:")
    print("- nike_shoes_data.json (detailed data)")
    print("- nike_shoes_data.csv (spreadsheet format)")
    print("- captions.txt (image captions only)")
    print("- images/ (downloaded images)")


if __name__ == "__main__":
    main()