import unittest
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

class RideBookingTest(unittest.TestCase):

    def setUp(self):
        self.driver = webdriver.Chrome(executable_path=r'Path_to_chromedriver')
        self.driver.get('https://url_of_the_booking_website.com')

    def test_ride_booking(self):
        search_source = WebDriverWait(self.driver, 10).until(EC.presence_of_element_located((By.ID, 'source_id')))
        search_destination = WebDriverWait(self.driver, 10).until(EC.presence_of_element_located((By.ID, 'destination_id')))

        search_button = WebDriverWait(self.driver, 10).until(EC.element_to_be_clickable((By.ID, 'search_btn_id')))
        
        search_source.clear()
        search_source.send_keys('A')
        
        search_destination.clear()
        search_destination.send_keys('B')
        
        search_button.click()
        
        element = WebDriverWait(self.driver, 10).until(EC.presence_of_element_located((By.XPATH, 'xpath_of_the_element_after_search')))
        self.assertIsNotNone(element)

    def tearDown(self):
        self.driver.quit()

if __name__ == '__main__':
    unittest.main()