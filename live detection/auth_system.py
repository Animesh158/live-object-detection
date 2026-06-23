import json
import hashlib
import os
from pathlib import Path


class AuthSystem:
    def __init__(self, users_file='users.json'):
        """Initialize the authentication system"""
        self.users_file = users_file
        self.users = self._load_users()
        
    def _load_users(self):
        """Load users from JSON file"""
        if os.path.exists(self.users_file):
            try:
                with open(self.users_file, 'r') as f:
                    return json.load(f)
            except:
                return {}
        return {}
    
    def _save_users(self):
        """Save users to JSON file"""
        with open(self.users_file, 'w') as f:
            json.dump(self.users, f, indent=4)
    
    def _hash_password(self, password):
        """Hash password using SHA256"""
        return hashlib.sha256(password.encode()).hexdigest()
    
    def register(self, username, password):
        """
        Register a new user
        
        Args:
            username: Username for the new account
            password: Password for the new account
            
        Returns:
            tuple: (success: bool, message: str)
        """
        if not username or not password:
            return False, "Username and password cannot be empty"
        
        if username in self.users:
            return False, "Username already exists"
        
        if len(password) < 4:
            return False, "Password must be at least 4 characters"
        
        self.users[username] = {
            'password': self._hash_password(password),
            'created_at': str(Path(self.users_file).stat().st_mtime if os.path.exists(self.users_file) else 0)
        }
        self._save_users()
        return True, "Registration successful"
    
    def login(self, username, password):
        """
        Authenticate a user
        
        Args:
            username: Username to authenticate
            password: Password to verify
            
        Returns:
            tuple: (success: bool, message: str)
        """
        if not username or not password:
            return False, "Username and password cannot be empty"
        
        if username not in self.users:
            return False, "Invalid username or password"
        
        if self.users[username]['password'] == self._hash_password(password):
            return True, "Login successful"
        else:
            return False, "Invalid username or password"
    
    def change_password(self, username, old_password, new_password):
        """
        Change user password
        
        Args:
            username: Username
            old_password: Current password
            new_password: New password
            
        Returns:
            tuple: (success: bool, message: str)
        """
        success, _ = self.login(username, old_password)
        if not success:
            return False, "Current password is incorrect"
        
        if len(new_password) < 4:
            return False, "New password must be at least 4 characters"
        
        self.users[username]['password'] = self._hash_password(new_password)
        self._save_users()
        return True, "Password changed successfully"
